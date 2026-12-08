import Foundation
import Virtualization

// Two read-only images and an output-only serial port; no NIC or host shares.
final class Delegate: NSObject, VZVirtualMachineDelegate {
    func guestDidStop(_ virtualMachine: VZVirtualMachine) { exit(0) }
    func virtualMachine(_ virtualMachine: VZVirtualMachine, didStopWithError error: Error) {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
}

guard CommandLine.arguments.count == 4 else { exit(2) }
let boot = VZLinuxBootLoader(kernelURL: URL(fileURLWithPath: CommandLine.arguments[1]))
boot.commandLine = "console=hvc0 root=/dev/vda rootfstype=squashfs ro init=/init panic=0 quiet"
let config = VZVirtualMachineConfiguration()
config.bootLoader = boot
config.cpuCount = 1
config.memorySize = 1024 * 1024 * 1024
config.storageDevices = try CommandLine.arguments[2...3].map { path in
    VZVirtioBlockDeviceConfiguration(attachment: try VZDiskImageStorageDeviceAttachment(
        url: URL(fileURLWithPath: path), readOnly: true))
}
config.entropyDevices = [VZVirtioEntropyDeviceConfiguration()]
let serial = VZVirtioConsoleDeviceSerialPortConfiguration()
serial.attachment = VZFileHandleSerialPortAttachment(fileHandleForReading: nil,
                                                      fileHandleForWriting: .standardOutput)
config.serialPorts = [serial]
try config.validate()
let vm = VZVirtualMachine(configuration: config)
let delegate = Delegate()
vm.delegate = delegate
vm.start { result in
    if case .failure(let error) = result {
        FileHandle.standardError.write(Data("\(error)\n".utf8))
        exit(1)
    }
}
RunLoop.main.run()
