import CoreGraphics
import CoreML
import CryptoKit
import Foundation
import ImageIO
import LoomNative
import UniformTypeIdentifiers
import XCTest
@testable import WorkshopCore

final class CreateMLClassifierContractTests: XCTestCase {
    func testFactoryImportedTensorExportHasNoClassifierWeightsAndReadsItsNativeCatalog() throws {
        let app = try fixture(); defer { try? FileManager.default.removeItem(at: app) }
        let (_, manifest) = try readStudio(app)
        XCTAssertNil(manifest.classifier.weightsPath)
        XCTAssertEqual(manifest.classifier.inputType, "multiArray")
        XCTAssertEqual(manifest.classifier.inputShape?.prefix(2), [1, 3])
        XCTAssertEqual(Set(manifest.classifier.labels.map(\.id)), Set(manifest.categories.map(\.id)))
    }

    func testNativeImageClassifierMustMatchEveryFixedSourceLabel() throws {
        let app = try fixture(); defer { try? FileManager.default.removeItem(at: app) }
        let root = app.appendingPathComponent("Contents/Resources/TextureLoom")
        let asset = URL(fileURLWithPath: #filePath).deletingLastPathComponent().deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("LoomFactory/Resources/DTTC3.mlmodel")
        guard FileManager.default.fileExists(atPath: asset.path) else { throw XCTSkip("Requires the trained Create ML fixture.") }
        let native = root.appendingPathComponent("native.mlmodelc")
        try FileManager.default.copyItem(at: MLModel.compileModel(at: asset), to: native)
        let configuration = MLModelConfiguration(); configuration.computeUnits = .cpuOnly
        let description = try MLModel(contentsOf: native, configuration: configuration).modelDescription
        let labels = try XCTUnwrap(description.classLabels as? [String]).enumerated().map {
            ["id": "native-dataset-\($0.offset)", "name": $0.element, "sourceLabel": $0.element]
        }
        let input = try XCTUnwrap(description.inputDescriptionsByName.first { $0.value.type == .image })
        let constraint = try XCTUnwrap(input.value.imageConstraint)
        let manifestURL = root.appendingPathComponent("manifest.json")
        var document = try JSONSerialization.jsonObject(with: Data(contentsOf: manifestURL)) as! [String: Any]
        let original = (document["categories"] as! [[String: Any]])[0]
        document["categories"] = labels.map { label in
            var category = original; category["id"] = label["id"]; category["name"] = label["name"]; return category
        }
        document["classifier"] = ["architecture": "create-ml-image-classifier-v1", "format": "coreml", "path": native.lastPathComponent,
            "inputName": input.key, "outputName": try XCTUnwrap(description.predictedFeatureName), "inputType": "image",
            "inputWidth": constraint.pixelsWide, "inputHeight": constraint.pixelsHigh, "inputColorSpace": "RGB", "labels": labels]
        var files: [[String: String]] = []
        let entries = FileManager.default.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey])!
        for case let file as URL in entries where try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true && file.lastPathComponent != "manifest.json" {
            files.append(["path": String(file.standardizedFileURL.resolvingSymlinksInPath().path.dropFirst(root.path.count + 1)), "sha256": try fileSHA(file)])
        }
        document["files"] = files
        try JSONSerialization.data(withJSONObject: document).write(to: manifestURL)
        let (base, manifest) = try readStudio(app)
        XCTAssertEqual(base.categories.count, labels.count)
        XCTAssertNil(manifest.classifier.weightsPath)
        var classifier = document["classifier"] as! [String: Any]
        var mismatched = labels; mismatched[0]["sourceLabel"] = "Absent classifier label"
        classifier["labels"] = mismatched; document["classifier"] = classifier
        try JSONSerialization.data(withJSONObject: document).write(to: manifestURL)
        XCTAssertThrowsError(try readStudio(app))
    }

    func testV2NativeRGBClassifierValidatesCatalogAndClassifiesFullRectangularField() async throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("workshop-v2-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let app = root.appendingPathComponent("Texture Studio.app")
        let payload = app.appendingPathComponent("Contents/Resources/TextureLoom", isDirectory: true)
        try FileManager.default.createDirectory(at: payload, withIntermediateDirectories: true)
        try PropertyListSerialization.data(fromPropertyList: ["CFBundleIdentifier": "org.ipde.texture-studio"], format: .xml, options: 0)
            .write(to: app.appendingPathComponent("Contents/Info.plist"))

        let bricksID = "dataset-" + SHA256.hash(data: Data("bricks".utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
        let woodID = "dataset-" + SHA256.hash(data: Data("wood".utf8)).prefix(8).map { String(format: "%02x", $0) }.joined()
        let classifier = try NativeClassifier(size: 1024, width: 8, labels: [bricksID, woodID])
        let session = try NativeClassifierSession(model: classifier, seed: 11, weightDecay: 0.01)
        let weights = session.weights()
        try NativeWeights.write(weights, to: payload.appendingPathComponent("classifier.safetensors"))
        let mlmodel = payload.appendingPathComponent("classifier.mlmodel")
        try classifier.export(weights: weights, to: mlmodel)
        let compiled = try await MLModel.compileModel(at: mlmodel)
        try FileManager.default.removeItem(at: mlmodel)
        let nativeClassifier = payload.appendingPathComponent("classifier.mlmodelc")
        try FileManager.default.moveItem(at: compiled, to: nativeClassifier)

        let arch = try NativeArchitecture(mapKind: "depth", width: 4, blocks: 1)
        let modelDir = payload.appendingPathComponent("models/depth", isDirectory: true)
        try FileManager.default.createDirectory(at: modelDir, withIntermediateDirectories: true)
        try Data("native".utf8).write(to: modelDir.appendingPathComponent("depth.mlmodel"))
        try Data("weights".utf8).write(to: modelDir.appendingPathComponent("depth.safetensors"))
        try JSONSerialization.data(withJSONObject: ["architecture": arch.identifier, "architecture_config": arch.descriptor])
            .write(to: modelDir.appendingPathComponent("model.json"))

        var files: [[String: String]] = []
        let enumerator = FileManager.default.enumerator(at: payload, includingPropertiesForKeys: [.isRegularFileKey])!
        for file in enumerator.allObjects.compactMap({ $0 as? URL })
        where try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
            let relative = String(file.standardizedFileURL.resolvingSymlinksInPath().path.dropFirst(payload.standardizedFileURL.resolvingSymlinksInPath().path.count + 1))
            files.append(["path": relative, "sha256": try fileSHA(file)])
        }
        let labels = [["id": bricksID, "name": "Bricks", "sourceLabel": bricksID],
                      ["id": woodID, "name": "Wood", "sourceLabel": woodID]]
        let models = [["map": "depth", "path": "models/depth/depth.mlmodel", "weightsPath": "models/depth/depth.safetensors", "architecture": arch.identifier]]
        let manifest: [String: Any] = [
            "schema": "texture-loom.package.v1", "id": UUID().uuidString, "name": "V2 Fixture", "version": "1.0.0",
            "classifier": ["architecture": "loom-factory-texture-cnn-v2", "format": "coreml", "path": "classifier.mlmodelc",
                "weightsPath": "classifier.safetensors", "inputName": "native_rgb", "outputName": "category",
                "inputType": "multiArray", "inputShape": [1, 3, 1024, 1024], "labels": labels],
            "categories": [["id": bricksID, "name": "Bricks", "version": "1.0.0", "models": models],
                           ["id": woodID, "name": "Wood", "version": "1.0.0", "models": models]],
            "files": files
        ]
        try JSONSerialization.data(withJSONObject: manifest).write(to: payload.appendingPathComponent("manifest.json"))

        let (_, parsed) = try readStudio(app)
        XCTAssertEqual(parsed.classifier.architecture, "loom-factory-texture-cnn-v2")

        func writePNG(_ url: URL, width: Int, height: Int) throws {
            let bytes = [UInt8](repeating: 140, count: width * height * 4)
            let provider = CGDataProvider(data: Data(bytes) as CFData)!
            let image = try XCTUnwrap(CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                bytesPerRow: width * 4, space: CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipLast.rawValue),
                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent))
            let dest = try XCTUnwrap(CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil))
            CGImageDestinationAddImage(dest, image, nil)
            XCTAssertTrue(CGImageDestinationFinalize(dest))
        }

        let rectSource = root.appendingPathComponent("rect_source", isDirectory: true)
        try FileManager.default.createDirectory(at: rectSource, withIntermediateDirectories: true)
        try writePNG(rectSource.appendingPathComponent("mat_diff.png"), width: 1024, height: 1057)
        try writePNG(rectSource.appendingPathComponent("mat_disp.png"), width: 1024, height: 1057)
        let rectProject = try WorkshopProject(sourceFolder: rectSource, textureStudio: app)
        var options = WorkshopOptions()
        options.imageSize = 1024
        try await rectProject.updateOptions(options)
        let planned = try await rectProject.plan(progress: { _ in })
        XCTAssertFalse(planned.requiresClassification)

        let smallSource = root.appendingPathComponent("small_source", isDirectory: true)
        try FileManager.default.createDirectory(at: smallSource, withIntermediateDirectories: true)
        try writePNG(smallSource.appendingPathComponent("mat_diff.png"), width: 64, height: 64)
        try writePNG(smallSource.appendingPathComponent("mat_disp.png"), width: 64, height: 64)
        let smallProject = try WorkshopProject(sourceFolder: smallSource, textureStudio: app)
        var smallOptions = WorkshopOptions()
        smallOptions.imageSize = 64
        try await smallProject.updateOptions(smallOptions)
        do {
            _ = try await smallProject.plan(progress: { _ in })
            XCTFail("V2 classifier must reject diffuse maps smaller than 1024 pixels")
        } catch {
            XCTAssertTrue(error.localizedDescription.contains("1024"), error.localizedDescription)
        }
    }

    private func fixture() throws -> URL {
        let archive = URL(fileURLWithPath: "/Users/andrewsmith/Library/Application Support/Loom Factory/Validation/classifier-folder-fix/IntegrationTextureLoom.textureloom")
        guard FileManager.default.fileExists(atPath: archive.path) else { throw XCTSkip("Requires a genuine imported-classifier Loom Factory export.") }
        let app = FileManager.default.temporaryDirectory.appendingPathComponent("workshop-native-\(UUID().uuidString).app")
            .standardizedFileURL.resolvingSymlinksInPath()
        let root = app.appendingPathComponent("Contents/Resources/TextureLoom")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try PropertyListSerialization.data(fromPropertyList: ["CFBundleIdentifier": "org.ipde.texture-studio"], format: .xml, options: 0)
            .write(to: app.appendingPathComponent("Contents/Info.plist"))
        let process = Process(); process.executableURL = URL(fileURLWithPath: "/usr/bin/ditto")
        process.arguments = ["-x", "-k", archive.path, root.path]
        try process.run(); process.waitUntilExit(); XCTAssertEqual(process.terminationStatus, 0)
        return app
    }
}
