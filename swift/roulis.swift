// roulis files... : roll angle (degrees) of the largest face of each photo -> one line "file<TAB>angle" per photo;
// a photo with no face prints nothing. Used to spot photos lying on their side.
import Foundation
import Vision
for f in CommandLine.arguments.dropFirst() {
  let h = VNImageRequestHandler(url: URL(fileURLWithPath: f), options: [:]); let r = VNDetectFaceRectanglesRequest()
  try? h.perform([r]); guard let o = (r.results ?? []).max(by: { $0.boundingBox.width * $0.boundingBox.height < $1.boundingBox.width * $1.boundingBox.height }) else { continue }
  let a = (o.roll?.doubleValue ?? 0) * 180 / Double.pi; print("\((f as NSString).lastPathComponent)\t\(String(format: "%.0f", a))") }
