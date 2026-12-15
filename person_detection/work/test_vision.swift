import Foundation
import Vision
import AppKit

guard CommandLine.arguments.count > 1 else { exit(2) }
let url = URL(fileURLWithPath: CommandLine.arguments[1])
guard let image = NSImage(contentsOf: url),
      let data = image.tiffRepresentation,
      let rep = NSBitmapImageRep(data: data),
      let cg = rep.cgImage else { exit(3) }

let request = VNDetectHumanRectanglesRequest()
request.upperBodyOnly = true
request.usesCPUOnly = true
let handler = VNImageRequestHandler(cgImage: cg, orientation: .up)
try handler.perform([request])
for result in request.results ?? [] {
    let b = result.boundingBox
    print(String(format: "%.3f %.4f %.4f %.4f %.4f", result.confidence, b.origin.x, b.origin.y, b.size.width, b.size.height))
}
