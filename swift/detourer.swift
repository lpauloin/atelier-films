// detourer <out> photo... : cutout mask of the subject (Apple Vision, foreground instances) at full definition
// (longest side up to 6240 pixels) -> <out>/<name>.png, 8-bit grey, white = subject. The folder <out> is created if needed.
// Output: one line per photo, "<name> ok <number of subjects found>", or "<name> illisible" (unreadable file),
// "<name> aucun sujet" (no subject found), or "<name> <error>".
import Foundation
import Vision
import ImageIO
import CoreImage
import UniformTypeIdentifiers
let A = CommandLine.arguments, out = A[1]; try? FileManager.default.createDirectory(atPath: out, withIntermediateDirectories: true)
let ctx = CIContext()
for f in A.dropFirst(2) { autoreleasepool {
  let n = ((f as NSString).lastPathComponent as NSString).deletingPathExtension
  guard let s = CGImageSourceCreateWithURL(URL(fileURLWithPath: f) as CFURL, nil),
    let im = CGImageSourceCreateThumbnailAtIndex(s, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: 6240] as CFDictionary) else { print(n, "illisible"); return }
  let r = VNGenerateForegroundInstanceMaskRequest(), h = VNImageRequestHandler(cgImage: im)
  do { try h.perform([r]); guard let o = r.results?.first else { print(n, "aucun sujet"); return }
    let b = try o.generateScaledMaskForImage(forInstances: o.allInstances, from: h), c = CIImage(cvPixelBuffer: b)
    try ctx.writePNGRepresentation(of: c, to: URL(fileURLWithPath: "\(out)/\(n).png"), format: .L8, colorSpace: CGColorSpace(name: CGColorSpace.linearGray)!)
    print(n, "ok", o.allInstances.count)
  } catch { print(n, "\(error)") }
} }
