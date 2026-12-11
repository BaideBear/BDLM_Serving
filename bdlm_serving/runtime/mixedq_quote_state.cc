// Read already validated, revision-local LLaDA heads for the ordinary menu cache.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {
constexpr long kBlock = 32;
constexpr long kStallLimit = 8 * kBlock + 2;
constexpr Py_ssize_t kQuoteFields = 7;
constexpr Py_ssize_t kStateFields = 9;
constexpr int kLanes = 5;
constexpr int kGainCount = 33 * 33 * 33 * kLanes;

// Matches the native price solver input. Offers are stored separately because
// the price search uses paid rows, and multiple offers can pay the same rows.
struct PriceRow {
    double gain;
    std::int32_t rows;
    std::int32_t flags;
};
static_assert(sizeof(PriceRow) == 16);

struct FlatOutput {
    const char* gains;
    char* rows;
    char* offers;
    PyObject* columns;
    PyObject* quote_joint;
    PyObject* eos_debt_label;
    PyObject* position_keys;
    PyObject* resident_label;
    PyObject* spawn_label;
    Py_ssize_t* packed_head_hits;
};

struct Decref {
    void operator()(PyObject* p) const { Py_DECREF(p); }
};
using Ref = std::unique_ptr<PyObject, Decref>;

// Intern names once per call, rather than constructing attribute names per request.
struct Field {
    Ref name;
    explicit Field(const char* s) : name(PyUnicode_InternFromString(s)) {}
    Ref get(PyObject* obj) const { return Ref(PyObject_GetAttr(obj, name.get())); }
};

struct HeadFields {
    Field origin{"origin"}, end{"end"}, ids{"ids"}, mask_id{"mask_id"},
          initialized{"initialized"}, dirty{"dirty"};
};

struct Fields : HeadFields {
    Field state{"state"}, ctrl{"ctrl"}, paid_head{"_paid_head"}, spawn{"spawn_fired"},
          spec{"spec"}, request_id{"request_id"}, version{"version"}, head{"head"},
          pending{"pending"}, stall{"stall"}, eos{"eos_stop"}, done{"done"}, failed{"failed"},
          early{"early_resident"}, law{"law"}, num{"num"}, den{"den"},
          start{"start"}, size{"size"}, masks{"masks"}, resident{"resident"},
          eos_in{"eos_in"}, opened{"opened"}, resampled{"resampled_blocks"};
};

struct HeadBits {
    long start = 0;
    long size = 0;
    std::uint32_t masks = 0, resident = 0, dirty = 0;
};

struct BlockSets {
    Ref masks{PyFrozenSet_New(nullptr)};
    Ref dirty{PyFrozenSet_New(nullptr)};
    Ref resident{PyFrozenSet_New(nullptr)};
};

using PackedHead = std::array<std::uint32_t, 5>;

PyObject* position_key(PyObject* positions, long pos, Ref& fallback) {
    if (positions && pos >= 0 && pos < PyTuple_GET_SIZE(positions)) {
        return PyTuple_GET_ITEM(positions, pos);
    }
    fallback.reset(PyLong_FromLong(pos));
    return fallback.get();
}

bool live_head_bits(PyObject* ctrl, long head, const HeadFields& fields, HeadBits& bits,
                    PyObject* known_dirty = nullptr, PyObject* positions = nullptr,
                    BlockSets* block = nullptr) {
    const auto origin = fields.origin.get(ctrl);
    const auto end = fields.end.get(ctrl);
    const auto ids = fields.ids.get(ctrl);
    const auto mask_id = fields.mask_id.get(ctrl);
    const auto initialized = fields.initialized.get(ctrl);
    const auto owned_dirty = known_dirty ? Ref() : fields.dirty.get(ctrl);
    auto* const dirty = known_dirty ? known_dirty : owned_dirty.get();
    if (!origin || !end || !ids || !mask_id || !initialized || !dirty) {
        return false;
    }
    const long first = std::max(head, PyLong_AsLong(origin.get()));
    const long last = std::min(head + kBlock, PyLong_AsLong(end.get()));
    if (PyErr_Occurred() || !PyList_CheckExact(ids.get()) || first < head
            || first >= last || last > PyList_GET_SIZE(ids.get())) {
        return false;
    }
    bits.start = first;
    bits.size = last - first;
    const long mask = PyLong_AsLong(mask_id.get());
    const bool has_dirty = PySet_Size(dirty) > 0;
    if (PyErr_Occurred()) {
        return false;
    }
    for (long pos = first; pos < last; ++pos) {
        const std::uint32_t bit = std::uint32_t{1} << (pos - first);
        const long token = PyLong_AsLong(PyList_GET_ITEM(ids.get(), pos));
        Ref owned_row;
        auto* const row = position_key(positions, pos, owned_row);
        if (!row || PyErr_Occurred()) {
            return false;
        }
        const int present = PySet_Contains(initialized.get(), row);
        const int pending = has_dirty ? PySet_Contains(dirty, row) : 0;
        if (present < 0 || pending < 0) {
            return false;
        }
        bits.masks |= token == mask ? bit : 0;
        bits.resident |= present ? bit : 0;
        bits.dirty |= pending ? bit : 0;
        if (block && ((token == mask && PySet_Add(block->masks.get(), row) < 0)
                      || (pending && PySet_Add(block->dirty.get(), row) < 0)
                      || (present && PySet_Add(block->resident.get(), row) < 0))) {
            return false;
        }
    }
    return true;
}

PyObject* no_hit() {
    if (PyErr_Occurred()) {
        return nullptr;
    }
    Py_RETURN_NONE;
}

bool unpack_head(PyObject* snapshot, long head, HeadBits& bits) {
    if (PyTuple_GET_SIZE(snapshot) != 4) {
        return false;
    }
    auto* const blob = PyTuple_GET_ITEM(snapshot, 3);
    if (!PyBytes_CheckExact(blob) || PyBytes_GET_SIZE(blob) != sizeof(PackedHead)) {
        return false;
    }
    PackedHead packed{};
    std::memcpy(packed.data(), PyBytes_AS_STRING(blob), sizeof(packed));
    const auto [start, size, masks, resident, dirty] = packed;
    if (start < head || start - head >= kBlock || size < 1 || size > kBlock - (start - head)) {
        return false;
    }
    if (size < kBlock && ((masks | resident | dirty) >> size)) {
        return false;
    }
    bits = {static_cast<long>(start), static_cast<long>(size), masks, resident, dirty};
    return true;
}

PyObject* snapshot_paid_block(PyObject*, PyObject* args) {
    PyObject *ctrl, *positions, *block_factory;
    long head;
    if (!PyArg_ParseTuple(args, "O!OOl", &PyTuple_Type, &positions, &block_factory, &ctrl, &head)) {
        return nullptr;
    }
    if (head < 0 || head > PY_SSIZE_T_MAX - kBlock) {
        return no_hit();
    }
    const HeadFields fields;
    BlockSets sets;
    HeadBits bits;
    if (!sets.masks || !sets.dirty || !sets.resident || PyErr_Occurred()) {
        return nullptr;
    }
    if (!live_head_bits(ctrl, head, fields, bits, nullptr, positions, &sets)
            || static_cast<unsigned long>(bits.start) > UINT32_MAX) {
        return no_hit();
    }
    const Ref start(PyLong_FromLong(bits.start)), size(PyLong_FromLong(bits.size));
    if (!start || !size) {
        return nullptr;
    }
    PyObject* inputs[]{start.get(), size.get(), sets.masks.get(), sets.dirty.get(), sets.resident.get()};
    const Ref block(PyObject_Vectorcall(block_factory, inputs, std::size(inputs), nullptr));
    if (!block) {
        return nullptr;
    }
    const PackedHead packed{static_cast<std::uint32_t>(bits.start), static_cast<std::uint32_t>(bits.size),
                            bits.masks, bits.resident, bits.dirty};
    const Ref blob(PyBytes_FromStringAndSize(reinterpret_cast<const char*>(packed.data()), sizeof(packed)));
    return blob ? PyTuple_Pack(2, block.get(), blob.get()) : nullptr;
}

void replace_field(PyObject* output, Py_ssize_t index, PyObject* value) {
    auto* const previous = PyList_GET_ITEM(output, index);
    Py_INCREF(value);
    PyList_SET_ITEM(output, index, value);
    Py_DECREF(previous);
}

bool write_numeric_columns(PyObject* columns, Py_ssize_t index, PyObject* rid, PyObject* revision,
                           Py_ssize_t masks, Py_ssize_t unresolved, Py_ssize_t dirty, bool has_joint,
                           PyObject* successor, PyObject* spawn, bool current) {
    const Ref m(PyLong_FromSsize_t(masks)), u(PyLong_FromSsize_t(unresolved)),
              d(PyLong_FromSsize_t(dirty)), k(PyLong_FromLong(has_joint));
    if (!m || !u || !d || !k) {
        return false;
    }
    const std::array<PyObject*, kStateFields> values{
        rid, revision, m.get(), u.get(), d.get(), k.get(), successor, spawn, current ? Py_True : Py_False};
    for (Py_ssize_t field = 0; field < kStateFields; ++field) {
        replace_field(PyTuple_GET_ITEM(columns, field), index, values[field]);
    }
    return true;
}

PyObject* pack_eos(const FlatOutput& out, Py_ssize_t index, const Fields& f, PyObject* state,
                   PyObject* ctrl, PyObject* revision, PyObject* spawn, long head, bool current) {
    const auto dirty = f.dirty.get(ctrl);
    if (!dirty) {
        return nullptr;
    }
    const auto total = PySet_Size(dirty.get());
    HeadBits bits;
    if (total < 1 || !live_head_bits(ctrl, head, f, bits, dirty.get(), out.position_keys)) {
        return no_hit();
    }
    const auto head_dirty = __builtin_popcount(bits.dirty);
    Py_ssize_t tail_dirty = 0;
    if (total > head_dirty) {
        const Ref rows(PyObject_GetIter(dirty.get()));
        if (!rows) {
            return nullptr;
        }
        while (Ref pos{PyIter_Next(rows.get())}) {
            tail_dirty += PyLong_AsLong(pos.get()) >= head + kBlock;
        }
        if (PyErr_Occurred()) {
            return nullptr;
        }
    }
    // Same mandatory grant as terminal_budget_state. Seeing tail debt is
    // independent of whether this particular grant reaches it.
    const int offer = tail_dirty && total - tail_dirty < kBlock ? 2*kBlock : kBlock;
    const int paid = static_cast<int>(std::min<Py_ssize_t>(offer, total));
    std::array<PriceRow, kLanes> rows{};
    std::array<unsigned char, kLanes> offers{};
    rows[0] = {0., paid, (offer == 2*kBlock ? 1 : 0) | (paid == total ? 2 : 0)};
    offers[0] = offer;
    const auto spec = f.spec.get(state);
    if (!spec) {
        return nullptr;
    }
    const auto rid = f.request_id.get(spec.get());
    if (!rid || !write_numeric_columns(out.columns, index, rid.get(), revision, __builtin_popcount(bits.masks),
                                       bits.size - __builtin_popcount(bits.resident), head_dirty, false,
                                       tail_dirty ? out.eos_debt_label : Py_None, spawn, current)) {
        return nullptr;
    }
    std::memcpy(out.rows + index * sizeof(rows), rows.data(), sizeof(rows));
    std::memcpy(out.offers + index * sizeof(offers), offers.data(), sizeof(offers));
    Py_RETURN_FALSE;  // Native terminal quote, distinct from an ordinary hit or miss.
}

struct JointQuote {
    PyObject* successor = Py_None;
    int rows = 0;
    bool sampled = false;
};

// Read-only equivalent of successor_offer and _joint_budget_usage for the frozen
// controller. The payment path continues to check authorization and selected rows.
bool inline_joint_quote(const FlatOutput& out, const Fields& f, PyObject* ctrl,
                        PyObject* head_key, PyObject* tail_key, long tail, long start,
                        long size, long mask_count, long head_dirty, bool resident, JointQuote& quote) {
    const auto end = f.end.get(ctrl);
    if (!end) {
        return false;
    }
    // Optional head-mask gate (2B only when the head has at most N masks left).
    if (const char* gate_env = std::getenv("BDLM_2B_HEAD_MASK_GATE")) {
        if (mask_count > std::atol(gate_env)) {
            return true;  // no joint offer while the head is still masked
        }
    }
    const auto stop = PyLong_AsLong(end.get());
    if (PyErr_Occurred()) {
        return false;
    }
    if (stop < tail || stop - tail < kBlock) {
        return true;
    }
    const Ref eos(PyObject_CallMethodOneArg(ctrl, f.eos_in.name.get(), head_key));
    if (!eos || (eos.get() != Py_True && eos.get() != Py_False)) {
        return false;
    }
    if (eos.get() == Py_True) {
        return true;
    }
    const auto ids = f.ids.get(ctrl);
    const auto mask = f.mask_id.get(ctrl);
    if (!ids || !mask || !PyList_CheckExact(ids.get()) || tail+kBlock > PyList_GET_SIZE(ids.get())) {
        return false;
    }
    const long mask_id = PyLong_AsLong(mask.get());
    if (PyErr_Occurred()) {
        return false;
    }
    auto tail_mask_at = [&](long pos) {
        return PyLong_AsLong(PyList_GET_ITEM(ids.get(), pos)) == mask_id;
    };
    if (!resident) {
        const auto opened = f.opened.get(ctrl);
        const auto origin = f.origin.get(ctrl);
        const auto initialized = f.initialized.get(ctrl);
        if (!opened || !origin || !initialized) {
            return false;
        }
        const long first = PyLong_AsLong(origin.get());
        const int already_opened = PySet_Contains(opened.get(), tail_key);
        if (PyErr_Occurred() || already_opened < 0) {
            return false;
        }
        if (tail % kBlock || first > tail || already_opened) {
            return true;
        }
        for (long pos = tail; pos < tail+kBlock; ++pos) {
            Ref fallback;
            auto* const key = position_key(out.position_keys, pos, fallback);
            if (!key) {
                return false;
            }
            const int initialized_row = PySet_Contains(initialized.get(), key);
            const bool masked = tail_mask_at(pos);
            if (initialized_row < 0 || PyErr_Occurred()) {
                return false;
            }
            if (initialized_row || !masked) {
                return true;
            }
        }
        quote = {out.spawn_label, static_cast<int>(size+kBlock), true};
        return true;
    }
    bool sampled = mask_count > 0;
    if (!sampled) {
        const auto resampled = f.resampled.get(ctrl);
        Ref fallback;
        auto* const first = position_key(out.position_keys, start, fallback);
        if (!resampled || !first) {
            return false;
        }
        const int head_resampled = head_dirty ? PySet_Contains(resampled.get(), first) : 1;
        if (head_resampled < 0) {
            return false;
        }
        sampled = !head_resampled;
        for (long pos = tail; !sampled && pos < tail+kBlock; ++pos) {
            sampled = tail_mask_at(pos);
        }
        if (PyErr_Occurred()) {
            return false;
        }
        if (!sampled) {
            const int tail_resampled = PySet_Contains(resampled.get(), tail_key);
            if (tail_resampled < 0) {
                return false;
            }
            if (!tail_resampled) {
                const auto dirty = f.dirty.get(ctrl);
                const Ref rows(dirty ? PyObject_GetIter(dirty.get()) : nullptr);
                if (!rows) {
                    return false;
                }
                while (Ref p{PyIter_Next(rows.get())}) {
                    const long pos = PyLong_AsLong(p.get());
                    if (pos >= tail && pos < tail+kBlock) {
                        sampled = true;
                        break;
                    }
                }
                if (PyErr_Occurred()) {
                    return false;
                }
            }
        }
    }
    quote = {out.resident_label, static_cast<int>(size+kBlock), sampled};
    return true;
}

bool pack_menu(const FlatOutput& out, Py_ssize_t index, long size, int masks, int unresolved,
               int dirty, int required, int clean_masks, int prefix, int joint_rows,
               bool joint_sampled, bool joint_closes) {
    if (masks < 0 || masks > size || unresolved < 0 || dirty < 0 || unresolved + dirty > kBlock
            || joint_rows < 0 || (joint_rows && joint_rows != size + kBlock)) {
        return false;
    }
    const std::array<int, kLanes> offers{4, 8, 16, 32, 64};
    std::array<PriceRow, kLanes> rows{};
    std::array<unsigned char, kLanes> active{};
    int used = 0;
    const auto cell = ((masks * 33 + unresolved) * 33 + dirty) * kLanes;
    const bool mandatory = !masks && !joint_sampled;
    for (int j = mandatory ? 3 : 0; j < (joint_rows && !mandatory ? kLanes : kLanes-1); ++j) {
        const int q = offers[j];
        int physical, flags;
        bool sampled;
        if (q == 2*kBlock) {
            physical = joint_rows;
            sampled = joint_sampled;
            flags = 1 | (joint_closes ? 2 : 0);
        } else {
            const int paid = std::min(q, dirty);
            const int room = q - paid;
            const int refresh = masks && room ? std::min({prefix, room / 8, room - (clean_masks > 0)}) : 0;
            const int drawn = masks ? refresh + std::min(clean_masks, room - refresh) : 0;
            const bool dense = q == kBlock && masks;
            physical = dense ? static_cast<int>(size) : paid + drawn;
            sampled = dense || drawn;
            flags = !masks && paid == required ? 2 : 0;
        }
        double gain = 0.;
        if (sampled) {
            std::memcpy(&gain, out.gains + (cell + j) * sizeof(double), sizeof(double));
            if (gain < 0.) {  // Missing atlas lane.
                continue;
            }
        }
        if (physical < 1) {
            return false;
        }
        rows[used] = {gain, physical, flags};
        active[used] = q;
        ++used;
    }
    if (!used) {
        return false;
    }
    // For a fixed ordinary state, paid + sampled is nondecreasing in the
    // offer, the full-head lane pays size and the joint lane also pays the tail.
    // Equal rows retain offer order.
    std::memcpy(out.rows + index * sizeof(rows), rows.data(), sizeof(rows));
    std::memcpy(out.offers + index * sizeof(active), active.data(), sizeof(active));
    return true;
}

PyObject* cached_ordinary(PyObject* live, PyObject* cache, PyObject* output, Py_ssize_t offset, const Fields& f,
                          bool allow_live_head, const FlatOutput* flat = nullptr) {
    const auto state = f.state.get(live);
    if (!state) {
        return nullptr;
    }
    const auto paid = f.paid_head.get(state.get());
    const auto spawn = f.spawn.get(state.get());
    const auto ctrl = f.ctrl.get(state.get());
    if (!paid || !spawn || !ctrl) {
        return nullptr;
    }
    auto* const quote_joint = flat ? flat->quote_joint : nullptr;
    const bool quote_eos = flat && flat->eos_debt_label;
    auto* const positions = flat ? flat->position_keys : nullptr;
    const bool has_paid = PyTuple_CheckExact(paid.get())
                       && (PyTuple_GET_SIZE(paid.get()) == 3 || PyTuple_GET_SIZE(paid.get()) == 4);
    if ((!has_paid && !allow_live_head) || (!quote_joint && !quote_eos && !positions && spawn.get() == Py_True)
            || ctrl.get() == Py_None) {
        return no_hit();
    }
    const auto live_head = f.head.get(ctrl.get());
    const auto revision = f.version.get(ctrl.get());
    const auto eos = f.eos.get(ctrl.get());
    const auto pending = f.pending.get(ctrl.get());
    const auto stall = f.stall.get(ctrl.get());
    const auto done = f.done.get(ctrl.get());
    const auto failed = f.failed.get(ctrl.get());
    if (!live_head || !revision || !eos || !pending || !stall || !done || !failed) {
        return nullptr;
    }
    const bool terminal = eos.get() != Py_None;
    if (done.get() != Py_False || failed.get() != Py_False
            || (terminal ? !quote_eos : pending.get() != Py_None || PyLong_AsLong(stall.get()) >= kStallLimit)) {
        return no_hit();
    }
    const bool current = has_paid
                      && PyObject_RichCompareBool(revision.get(), PyTuple_GET_ITEM(paid.get(), 0), Py_EQ) == 1
                      && PyObject_RichCompareBool(live_head.get(), PyTuple_GET_ITEM(paid.get(), 1), Py_EQ) == 1;
    if (PyErr_Occurred() || (!current && !allow_live_head)) {
        return no_hit();
    }
    const long aligned_head = PyLong_AsLong(live_head.get());
    if (PyErr_Occurred() || aligned_head < 0 || aligned_head > PY_SSIZE_T_MAX - kBlock) {
        return no_hit();
    }
    if (terminal) {
        return pack_eos(*flat, offset, f, state.get(), ctrl.get(), revision.get(), spawn.get(), aligned_head,
                        current);
    }
    const auto early = f.early.get(ctrl.get());
    if (!early) {
        return nullptr;
    }
    Ref owned_tail;
    auto* const tail = position_key(positions, aligned_head+kBlock, owned_tail);
    if (!tail) {
        return nullptr;
    }
    const int tail_resident = PySet_Contains(early.get(), tail);
    const bool joint_possible = tail_resident == 1 || spawn.get() == Py_True;
    if (tail_resident < 0 || (!quote_joint && !positions && joint_possible)) {
        return no_hit();
    }

    const auto law = f.law.get(ctrl.get());
    if (!law) {
        return nullptr;
    }
    const auto num = f.num.get(law.get());
    const auto den = f.den.get(law.get());
    if (!num || !den) {
        return nullptr;
    }
    // Only the frozen live law is supported by this experiment.
    if (PyLong_AsLong(num.get()) != 1 || PyLong_AsLong(den.get()) != 8 || PyErr_Occurred()) {
        return no_hit();
    }
    constexpr long limit = 2;
    long span_start = aligned_head, size_value = 0, prefix = 0;
    Py_ssize_t mask_count = 0, unresolved = 0, dirty_count = 0, required = 0, dirty_masks = 0;
    HeadBits bits;
    const bool packed_head = current && flat && flat->packed_head_hits && unpack_head(paid.get(), aligned_head, bits);
    if (!current || packed_head) {
        if (!packed_head && !live_head_bits(ctrl.get(), aligned_head, f, bits, nullptr, positions)) {
            return no_hit();
        }
        span_start = bits.start;
        size_value = bits.size;
        mask_count = __builtin_popcount(bits.masks);
        unresolved = size_value - __builtin_popcount(bits.resident);
        dirty_count = __builtin_popcount(bits.dirty);
        dirty_masks = __builtin_popcount(bits.masks & bits.dirty);
        if (bits.masks) {
            const auto left = (bits.masks & (0u - bits.masks)) - 1u;
            prefix = std::min(limit, static_cast<long>(__builtin_popcount(left & bits.resident & ~bits.dirty)));
        } else {
            required = unresolved + __builtin_popcount(bits.dirty & bits.resident);
        }
    } else {
        auto* const block = PyTuple_GET_ITEM(paid.get(), 2);
        const auto start = f.start.get(block);
        const auto size = f.size.get(block);
        const auto masks = f.masks.get(block);
        const auto dirty = f.dirty.get(block);
        const auto resident = f.resident.get(block);
        if (!start || !size || !masks || !dirty || !resident) {
            return nullptr;
        }
        if (!PyAnySet_Check(masks.get()) || !PyAnySet_Check(dirty.get()) || !PyAnySet_Check(resident.get())) {
            return no_hit();
        }
        mask_count = PySet_GET_SIZE(masks.get());
        if (mask_count == 0 && !allow_live_head) {
            return no_hit(); // Leave all closing and mandatory-payment menus to the controller.
        }
        const long first = PyLong_AsLong(start.get());
        span_start = first;
        size_value = PyLong_AsLong(size.get());
        unresolved = size_value - PySet_GET_SIZE(resident.get());
        dirty_count = PySet_GET_SIZE(dirty.get());
        if (PyErr_Occurred() || first < aligned_head || first - aligned_head >= kBlock
                || size_value < 1 || size_value > kBlock - (first - aligned_head) || unresolved < 0) {
            return no_hit();
        }
        const Ref masks_iter(PyObject_GetIter(masks.get()));
        if (!masks_iter) {
            return nullptr;
        }
        long anchor = first + size_value;
        while (Ref row{PyIter_Next(masks_iter.get())}) {
            anchor = std::min(anchor, PyLong_AsLong(row.get()));
            if (dirty_count) {
                const int is_dirty = PySet_Contains(dirty.get(), row.get());
                if (is_dirty < 0) {
                    return nullptr;
                }
                dirty_masks += is_dirty;
            }
        }
        if (PyErr_Occurred() || anchor < first) {
            return no_hit();
        }
        if (!mask_count) {
            const Ref dirty_iter(PyObject_GetIter(dirty.get()));
            if (!dirty_iter) {
                return nullptr;
            }
            required = unresolved;
            while (Ref row{PyIter_Next(dirty_iter.get())}) {
                const int contains = PySet_Contains(resident.get(), row.get());
                if (contains < 0) {
                    return nullptr;
                }
                required += contains;
            }
            if (PyErr_Occurred()) {
                return nullptr;
            }
        } else if (PySet_GET_SIZE(resident.get())) {
            for (long pos = anchor - 1; pos >= first && prefix < limit; --pos) {
                Ref owned_row;
                auto* const row = position_key(positions, pos, owned_row);
                if (!row) {
                    return nullptr;
                }
                const int is_resident = PySet_Contains(resident.get(), row);
                const int is_dirty = dirty_count ? PySet_Contains(dirty.get(), row) : 0;
                if (is_resident < 0 || is_dirty < 0) {
                    return nullptr;
                }
                prefix += is_resident && !is_dirty;
            }
        }
    }

    if (flat) {
        Ref joint;
        PyObject* successor = Py_None;
        int joint_rows = 0;
        bool joint_sampled = false, joint_closes = false;
        if (joint_possible && positions) {
            JointQuote inline_quote;
            if (!inline_joint_quote(*flat, f, ctrl.get(), live_head.get(), tail, aligned_head+kBlock,
                                    span_start, size_value, mask_count, dirty_count, tail_resident, inline_quote)) {
                return no_hit();
            }
            successor = inline_quote.successor;
            joint_rows = inline_quote.rows;
            joint_sampled = inline_quote.sampled;
            joint_closes = !joint_sampled;
        } else if (joint_possible) {
            const Ref start(PyLong_FromLong(span_start)), size(PyLong_FromLong(size_value)),
                      debt(PyLong_FromSsize_t(dirty_count));
            if (!start || !size || !debt) {
                return nullptr;
            }
            PyObject* args[]{state.get(), start.get(), size.get(), mask_count ? Py_True : Py_False, debt.get()};
            joint = Ref(PyObject_Vectorcall(quote_joint, args, std::size(args), nullptr));
            if (!joint) {
                return nullptr;
            }
            if (joint.get() != Py_None) {
                if (!PyTuple_CheckExact(joint.get()) || PyTuple_GET_SIZE(joint.get()) != 4) {
                    PyErr_SetString(PyExc_TypeError, "invalid joint quote from the frozen controller");
                    return nullptr;
                }
                successor = PyTuple_GET_ITEM(joint.get(), 0);
                const long rows = PyLong_AsLong(PyTuple_GET_ITEM(joint.get(), 1));
                if (PyErr_Occurred()) {
                    return nullptr;
                }
                if (rows < 0 || rows > 2*kBlock) {
                    return no_hit();
                }
                joint_rows = static_cast<int>(rows);
                joint_sampled = PyTuple_GET_ITEM(joint.get(), 2) == Py_True;
                joint_closes = PyTuple_GET_ITEM(joint.get(), 3) == Py_True;
            }
        }
        if (!pack_menu(*flat, offset, size_value, mask_count, unresolved, dirty_count, required,
                       mask_count - dirty_masks, prefix, joint_rows, joint_sampled, joint_closes)) {
            return no_hit();
        }
        const auto spec = f.spec.get(state.get());
        if (!spec) {
            return nullptr;
        }
        const auto rid = f.request_id.get(spec.get());
        if (!rid) {
            return nullptr;
        }
        if (flat->columns) {
            if (!write_numeric_columns(flat->columns, offset, rid.get(), revision.get(), mask_count, unresolved,
                                       dirty_count, joint_rows > 0, successor, spawn.get(), current)) {
                return nullptr;
            }
            if (packed_head) {
                ++*flat->packed_head_hits;
            }
            Py_RETURN_TRUE;
        }
        return Py_BuildValue("(OOnnnnOOO)", rid.get(), revision.get(), mask_count, unresolved, dirty_count,
                             Py_ssize_t{0}, Py_None, spawn.get(), current ? Py_True : Py_False);
    }
    const Ref mud(Py_BuildValue("(nnn)", mask_count, unresolved, dirty_count));
    if (!mud) {
        return nullptr;
    }
    const Ref key(Py_BuildValue("(lOnnnlOOO)", size_value, mud.get(), dirty_count, required,
                               mask_count - dirty_masks, prefix, Py_None, Py_None, law.get()));
    if (!key) {
        return nullptr;
    }
    auto* const hit = PyDict_GetItemWithError(cache, key.get());
    if (!hit || hit == Py_None) {
        return no_hit();
    }
    const auto spec = f.spec.get(state.get());
    if (!spec) {
        return nullptr;
    }
    const auto rid = f.request_id.get(spec.get());
    if (!rid) {
        return nullptr;
    }
    replace_field(output, offset, hit);
    replace_field(output, offset + 1, rid.get());
    replace_field(output, offset + 2, revision.get());
    for (Py_ssize_t i = 0; i < 3; ++i) {
        replace_field(output, offset + 3 + i, PyTuple_GET_ITEM(mud.get(), i));
    }
    replace_field(output, offset + 6, spawn.get());
    Py_RETURN_TRUE;
}

PyObject* cache_hits(PyObject*, PyObject* args) {
    PyObject* ready;
    PyObject* cache;
    PyObject* output;
    int allow_live_head = 0;
    if (!PyArg_ParseTuple(args, "O!O!O!|p", &PyTuple_Type, &ready, &PyDict_Type, &cache, &PyList_Type, &output,
                          &allow_live_head)) {
        return nullptr;
    }
    const auto n = PyTuple_GET_SIZE(ready);
    if (n > PY_SSIZE_T_MAX / kQuoteFields || PyList_GET_SIZE(output) != n * kQuoteFields) {
        PyErr_SetString(PyExc_ValueError, "native quote buffer does not match the FIFO wave");
        return nullptr;
    }
    const Fields fields;
    if (PyErr_Occurred()) {
        return nullptr;
    }
    for (Py_ssize_t i = 0; i < n; ++i) {
        const auto offset = i * kQuoteFields;
        const Ref quote(cached_ordinary(PyTuple_GET_ITEM(ready, i), cache, output, offset, fields, allow_live_head));
        if (!quote) {
            return nullptr;
        }
        if (quote.get() == Py_None && PyList_GET_ITEM(output, offset) != Py_None) {
            for (Py_ssize_t field = 0; field < kQuoteFields; ++field) {
                replace_field(output, offset + field, Py_None);
            }
        }
    }
    Py_RETURN_NONE;
}

PyObject* numeric_menus(PyObject*, PyObject* args) {
    PyObject *ready, *gains, *rows, *offers;
    PyObject* columns = nullptr;
    PyObject* quote_joint = nullptr;
    PyObject* positions = nullptr;
    int quote_eos = 0, packed_heads = 0;
    if (!PyArg_ParseTuple(args, "O!O!O!O!|O!OpO!p", &PyTuple_Type, &ready, &PyMemoryView_Type, &gains,
                          &PyByteArray_Type, &rows, &PyByteArray_Type, &offers, &PyTuple_Type, &columns,
                          &quote_joint, &quote_eos, &PyTuple_Type, &positions, &packed_heads)) {
        return nullptr;
    }
    if (quote_joint == Py_None) {
        quote_joint = nullptr;
    }
    if (quote_joint && !PyCallable_Check(quote_joint)) {
        PyErr_SetString(PyExc_TypeError, "joint quote authority must be callable");
        return nullptr;
    }
    const auto n = PyTuple_GET_SIZE(ready);
    const auto* view = PyMemoryView_GET_BUFFER(gains);
    if (n < 1 || n > 512 || view->itemsize != sizeof(double) || view->ndim != 1
            || !view->readonly || !view->format || std::strcmp(view->format, "d")
            || !PyBuffer_IsContiguous(view, 'C') || view->len != kGainCount * static_cast<Py_ssize_t>(sizeof(double))
            || PyByteArray_GET_SIZE(rows) != n * kLanes * static_cast<Py_ssize_t>(sizeof(PriceRow))
            || PyByteArray_GET_SIZE(offers) != n * kLanes) {
        PyErr_SetString(PyExc_ValueError, "native numeric menu input does not match the LLaDA layout");
        return nullptr;
    }
    if (columns) {
        if (PyTuple_GET_SIZE(columns) != kStateFields) {
            PyErr_SetString(PyExc_ValueError, "native numeric state column count does not match");
            return nullptr;
        }
        for (Py_ssize_t field = 0; field < kStateFields; ++field) {
            auto* column = PyTuple_GET_ITEM(columns, field);
            if (!PyList_CheckExact(column) || PyList_GET_SIZE(column) != n) {
                PyErr_SetString(PyExc_ValueError, "native numeric state column does not match the FIFO wave");
                return nullptr;
            }
            for (Py_ssize_t prior = 0; prior < field; ++prior) {
                if (PyTuple_GET_ITEM(columns, prior) == column) {
                    PyErr_SetString(PyExc_ValueError, "native numeric state columns must be independent");
                    return nullptr;
                }
            }
        }
    }
    const Ref eos_debt(quote_eos ? PyUnicode_InternFromString("eos_debt") : nullptr);
    const Ref resident(positions ? PyUnicode_InternFromString("resident") : nullptr),
              spawn(positions ? PyUnicode_InternFromString("spawn") : nullptr);
    if ((quote_eos && !eos_debt) || (positions && (!resident || !spawn))) {
        return nullptr;
    }
    Py_ssize_t packed_head_hits = 0;
    const FlatOutput flat{static_cast<const char*>(view->buf), PyByteArray_AS_STRING(rows),
                          PyByteArray_AS_STRING(offers), columns, quote_joint, eos_debt.get(),
                          positions, resident.get(), spawn.get(), packed_heads ? &packed_head_hits : nullptr};
    const Fields fields;
    Ref result(columns ? nullptr : PyList_New(n));
    if (PyErr_Occurred() || (!columns && !result)) {
        return nullptr;
    }
    Py_ssize_t hits = 0, terminal_hits = 0;
    for (Py_ssize_t index = 0; index < n; ++index) {
        Ref item(cached_ordinary(PyTuple_GET_ITEM(ready, index), nullptr, nullptr, index, fields, true, &flat));
        if (!item) {
            return nullptr;
        }
        if (!columns) {
            PyList_SET_ITEM(result.get(), index, item.release());
        } else if (item.get() != Py_None) {
            ++hits;
            terminal_hits += item.get() == Py_False;
        } else if (PyList_GET_ITEM(PyTuple_GET_ITEM(columns, 0), index) != Py_None) {
            for (Py_ssize_t field = 0; field < kStateFields; ++field) {
                replace_field(PyTuple_GET_ITEM(columns, field), index, Py_None);
            }
        }
    }
    if (packed_heads) {
        return Py_BuildValue("(nnn)", hits, terminal_hits, packed_head_hits);
    }
    if (quote_eos) {
        return Py_BuildValue("(nn)", hits, terminal_hits);
    }
    return columns ? PyLong_FromSsize_t(hits) : result.release();
}

PyObject* validate_ordered_budget(PyObject*, PyObject* args) {
    PyObject *ready, *grants, *tiers;
    if (!PyArg_ParseTuple(args, "OO!O!", &ready, &PyTuple_Type, &grants, &PyTuple_Type, &tiers)) {
        return nullptr;
    }
    if ((!PyTuple_CheckExact(ready) && !PyList_CheckExact(ready)) || !PyTuple_GET_SIZE(tiers)) {
        return no_hit();
    }
    const Ref roster(PySequence_Fast(ready, "expected a frozen request roster"));
    const Ref seen(PySet_New(nullptr));
    const auto n = PyTuple_GET_SIZE(grants);
    Ref offers(PyList_New(n));
    const Field state_field("state"), spec_field("spec"), rid_field("request_id"),
                ctrl_field("ctrl"), version_field("version"), joint_field("may_execute_2b");
    if (!roster || !seen || !offers || PyErr_Occurred()) {
        return nullptr;
    }
    if (PySequence_Fast_GET_SIZE(roster.get()) != n) {
        return no_hit();
    }
    auto* const joint_tier = PyTuple_GET_ITEM(tiers, PyTuple_GET_SIZE(tiers)-1);
    for (Py_ssize_t i = 0; i < n; ++i) {
        auto* const item = PyTuple_GET_ITEM(grants, i);
        if (!PyTuple_CheckExact(item) || PyTuple_GET_SIZE(item) != 3) {
            return no_hit();
        }
        auto* const rid = PyTuple_GET_ITEM(item, 0);
        auto* const revision = PyTuple_GET_ITEM(item, 1);
        auto* const offer = PyTuple_GET_ITEM(item, 2);
        if (!PyUnicode_CheckExact(rid) || !PyLong_CheckExact(revision) || !PyLong_CheckExact(offer)
                || PySet_Contains(seen.get(), rid) != 0) {
            return no_hit();
        }
        const auto state = state_field.get(PySequence_Fast_GET_ITEM(roster.get(), i));
        const auto spec = state ? spec_field.get(state.get()) : Ref();
        const auto ctrl = state ? ctrl_field.get(state.get()) : Ref();
        const auto live_rid = spec ? rid_field.get(spec.get()) : Ref();
        const auto live_revision = ctrl ? version_field.get(ctrl.get()) : Ref();
        if (!live_rid || !live_revision) {
            return nullptr;
        }
        if (PyObject_RichCompareBool(rid, live_rid.get(), Py_EQ) != 1
                || PyObject_RichCompareBool(revision, live_revision.get(), Py_EQ) != 1
                || PySequence_Contains(tiers, offer) != 1) {
            return no_hit();
        }
        const int joint = PyObject_RichCompareBool(offer, joint_tier, Py_EQ);
        if (joint < 0) {
            return nullptr;
        }
        if (joint) {
            const Ref allowed(PyObject_CallMethodNoArgs(state.get(), joint_field.name.get()));
            if (!allowed || allowed.get() != Py_True) {
                return no_hit();
            }
        }
        if (PySet_Add(seen.get(), rid) < 0) {
            return nullptr;
        }
        Py_INCREF(offer);
        PyList_SET_ITEM(offers.get(), i, offer);
    }
    return offers.release();
}

PyMethodDef methods[] = {{"cache_hits", cache_hits, METH_VARARGS, "Read ordinary revision-local cached quotes."},
                        {"numeric_menus", numeric_menus, METH_VARARGS, "Pack exact ordinary menus into price records."},
                        {"snapshot_paid_block", snapshot_paid_block, METH_VARARGS, "Build a paid Block and its packed row state."},
                        {"validate_ordered_budget", validate_ordered_budget, METH_VARARGS, "Validate a frozen FIFO budget vector."},
                        {nullptr, nullptr, 0, nullptr}};
PyModuleDef module = {PyModuleDef_HEAD_INIT, "_mixedq_quote_state", nullptr, -1, methods,
                      nullptr, nullptr, nullptr, nullptr};
}  // namespace

PyMODINIT_FUNC PyInit__mixedq_quote_state() {
    Ref result(PyModule_Create(&module));
    if (!result || PyModule_AddIntConstant(result.get(), "QUOTE_FIELDS", kQuoteFields) < 0
            || PyModule_AddIntConstant(result.get(), "LIVE_HEAD", 1) < 0
            || PyModule_AddIntConstant(result.get(), "NUMERIC_MENUS", 1) < 0
            || PyModule_AddIntConstant(result.get(), "NUMERIC_STATE_FIELDS", kStateFields) < 0
            || PyModule_AddIntConstant(result.get(), "NUMERIC_JOINT_MENU", 1) < 0
            || PyModule_AddIntConstant(result.get(), "NUMERIC_EOS_MENU", 1) < 0
            || PyModule_AddIntConstant(result.get(), "BATCHED_QUOTE", 1) < 0
            || PyModule_AddIntConstant(result.get(), "PACKED_PAID_HEAD", 1) < 0
            || PyModule_AddIntConstant(result.get(), "ORDERED_BUDGET_VALIDATOR", 1) < 0) {
        return nullptr;
    }
    return result.release();
}
