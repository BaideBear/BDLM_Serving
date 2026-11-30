import re
from html.parser import HTMLParser
from xml.etree import ElementTree

from tools.request_convergence_html import OUT, Report
from tools.request_experiment_designs import DESIGNS


class LinksAndControls(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.targets, self.checked = [], [], []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if "id" in a:
            self.ids.append(a["id"])
        if tag == "label":
            self.targets.append(a["for"])
        if tag == "a" and a["href"].startswith("#"):
            self.targets.append(a["href"][1:])
        if tag == "input" and "checked" in a:
            self.checked.append(a["name"])
        assert tag not in {"script", "iframe", "img", "link"}


def test_offline_report_rebuilds_and_all_controls_have_targets():
    report = Report()
    text = report.build()
    assert text == OUT.read_text()
    assert "@@" not in text
    assert "Q&lt;B" in text
    ui = LinksAndControls()
    ui.feed(text)
    assert len(set(ui.ids)) == len(ui.ids)
    assert set(ui.targets) <= set(ui.ids)
    assert len(report.nav) == 9
    assert len(set(ui.checked)) == len(ui.checked) == report.figures == 22
    svgs = re.findall(r"<svg .*?</svg>", text)
    assert len(svgs) == text.count('class="mechanism"') + text.count("<table>")
    assert text.count("<table>") == 62
    for chart in svgs:
        ElementTree.fromstring(chart)


def test_missing_refresh_counts_and_native_budgets_are_not_interpolated():
    report = Report()
    text = report.build()
    edit_plot = next(f for f in text.split("<figure") if 'data-design="edits"' in f)
    assert "<td>264</td><td>—</td><td>24</td>" in edit_plot
    assert re.search(r'<path d="M[\d.]+ [\d.]+ M[\d.]+ [\d.]+" fill="none"', edit_plot)
    final = text.split('id="release"')[1]
    assert "<td>—</td><td>—</td><td>—</td><td>85</td><td>—</td>" in final
    assert "<td>82</td><td>81</td><td>82</td><td>85</td><td>83</td>" in final
    assert "<td>83</td><td>85</td><td>88</td>" in final


def test_every_panel_leads_with_its_specific_protocol():
    text = OUT.read_text()
    keys = re.findall(r'<figure id="f\d+" data-design="([^"]+)">',text)
    assert len(keys) == len(set(keys)) == 22 and set(keys) == DESIGNS.keys()
    for chunk in re.findall(r'<figure .*?</figure>',text):
        assert chunk.index('class="aim"') < chunk.index('class="diagram"') < chunk.index('class="scope"') < chunk.index('class="pane')
        assert 'class="mechanism"' in chunk or 'class="lanes"' in chunk
