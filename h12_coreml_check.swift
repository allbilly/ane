// Public API format check only. No prediction, device connection or private API.
import Foundation
import CoreML

let args = CommandLine.arguments
guard args.count == 3 else {
    print("usage: swift h12_coreml_check.swift model.mlmodelc model.hwx")
    exit(2)
}
let cfg = MLModelConfiguration()
cfg.computeUnits = .cpuOnly
let model = try MLModel(contentsOf: URL(fileURLWithPath: args[1]), configuration: cfg)
print("Core ML control:", model.modelDescription.inputDescriptionsByName.keys.sorted())
let hwx = URL(fileURLWithPath: args[2])
guard FileManager.default.fileExists(atPath: hwx.path) else { exit(2) }
do {
    _ = try MLModel(contentsOf: hwx, configuration: cfg)
    print("HWX accepted by MLModel")
} catch let e as NSError {
    print("MLModel rejected HWX:", e.domain, e.code, e.localizedDescription)
}
do {
    let result = try MLModel.compileModel(at: hwx)
    print("HWX accepted by compileModel:", result)
} catch let e as NSError {
    print("compileModel rejected HWX:", e.domain, e.code, e.localizedDescription)
}
