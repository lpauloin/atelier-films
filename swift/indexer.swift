// indexer <folder> <out.jsonl> <thumbnails> : EXIF + Apple Vision analysis (on the Mac itself) of each photo of <folder>
// (jpg, jpeg, heic, png). Appends one JSON line per photo to <out.jsonl>; photos already listed there are skipped, so an
// interrupted run can be resumed. Writes a JPEG thumbnail (longest side 1600 pixels at most) into <thumbnails>.
// Prints "UNREADABLE <file>" for an unreadable photo and "ok <number of photos handled in this run>" at the end.
// Fields of a line: f file name; W, H size of the photo; w, h size of the thumbnail; ori EXIF orientation; date; focal focal
// length; shutter exposure time; aperture; iso; camera model; gps [latitude, N/S, longitude, E/W]; beauty aesthetic score;
// utility true for a utility picture (document, screenshot); words [[label, confidence]]; faces; people;
// attention areas that catch the eye; obj salient objects; fp feature print (base64) used to compare photos; err error message.
// Every box is [x, y (from the top), w, h] in fractions of the image.
import Foundation
import Vision
import ImageIO
import CoreGraphics
import UniformTypeIdentifiers
let A = CommandLine.arguments, dir = A[1], out = A[2], th = A[3]
let fm = FileManager.default
try? fm.createDirectory(atPath: th, withIntermediateDirectories: true)
var done = Set<String>()
if let s = try? String(contentsOfFile: out, encoding: .utf8) {
  for l in s.split(separator: "\n") { if let d = try? JSONSerialization.jsonObject(with: Data(l.utf8)) as? [String: Any], let f = d["f"] as? String { done.insert(f) } }
} else { fm.createFile(atPath: out, contents: nil) }
let H = FileHandle(forWritingAtPath: out)!; H.seekToEndOfFile()
let ext: Set<String> = ["jpg", "jpeg", "heic", "png"]
let files = try! fm.contentsOfDirectory(atPath: dir).filter { ext.contains(($0 as NSString).pathExtension.lowercased()) && !done.contains($0) }.sorted()
let lock = NSLock(), sem = DispatchSemaphore(value: 6), g = DispatchGroup()
func r3(_ x: Double) -> Double { (x * 1000).rounded() / 1000 }
func box(_ b: CGRect) -> [Double] { [r3(b.minX), r3(1 - b.maxY), r3(b.width), r3(b.height)] }   // x, y (from the top), w, h
for f in files {
  sem.wait(); g.enter()
  DispatchQueue.global().async { autoreleasepool {
    defer { sem.signal(); g.leave() }
    let u = URL(fileURLWithPath: dir + "/" + f); var d: [String: Any] = ["f": f]
    guard let src = CGImageSourceCreateWithURL(u as CFURL, nil),
      let im = CGImageSourceCreateThumbnailAtIndex(src, 0, [kCGImageSourceCreateThumbnailFromImageAlways: true, kCGImageSourceCreateThumbnailWithTransform: true, kCGImageSourceThumbnailMaxPixelSize: 1600] as CFDictionary)
    else { print("UNREADABLE", f); return }
    let p = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [String: Any] ?? [:]
    let ex = p["{Exif}"] as? [String: Any] ?? [:], ti = p["{TIFF}"] as? [String: Any] ?? [:]
    d["W"] = p["PixelWidth"]; d["H"] = p["PixelHeight"]; d["w"] = im.width; d["h"] = im.height; d["ori"] = p["Orientation"]
    d["date"] = ex["DateTimeOriginal"]; d["focal"] = ex["FocalLength"]; d["shutter"] = ex["ExposureTime"]; d["aperture"] = ex["FNumber"]; d["iso"] = (ex["ISOSpeedRatings"] as? [Any])?.first; d["camera"] = ti["Model"]
    if let gp = p["{GPS}"] as? [String: Any] { d["gps"] = [gp["Latitude"], gp["LatitudeRef"], gp["Longitude"], gp["LongitudeRef"]].map { "\($0 ?? "")" } }
    let q = URL(fileURLWithPath: th + "/" + (f as NSString).deletingPathExtension + ".jpg")
    if let w = CGImageDestinationCreateWithURL(q as CFURL, UTType.jpeg.identifier as CFString, 1, nil) { CGImageDestinationAddImage(w, im, [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary); CGImageDestinationFinalize(w) }
    let ae = VNCalculateImageAestheticsScoresRequest(), cl = VNClassifyImageRequest(), fa = VNDetectFaceRectanglesRequest(), sa = VNGenerateAttentionBasedSaliencyImageRequest(), ob = VNGenerateObjectnessBasedSaliencyImageRequest(), fp = VNGenerateImageFeaturePrintRequest(), hu = VNDetectHumanRectanglesRequest()
    do { try VNImageRequestHandler(cgImage: im).perform([ae, cl, fa, sa, ob, fp, hu]) } catch { d["err"] = "\(error)" }
    if let o = ae.results?.first { d["beauty"] = r3(Double(o.overallScore)); d["utility"] = o.isUtility }
    d["words"] = (cl.results ?? []).filter { $0.confidence > 0.08 }.prefix(14).map { [$0.identifier, r3(Double($0.confidence))] as [Any] }
    d["faces"] = (fa.results ?? []).map { box($0.boundingBox) }; d["people"] = (hu.results ?? []).map { box($0.boundingBox) }
    d["attention"] = (sa.results?.first?.salientObjects ?? []).map { box($0.boundingBox) }; d["obj"] = (ob.results?.first?.salientObjects ?? []).map { box($0.boundingBox) }
    if let o = fp.results?.first { d["fp"] = o.data.base64EncodedString() }
    lock.lock(); if let j = try? JSONSerialization.data(withJSONObject: d) { H.write(j); H.write(Data("\n".utf8)) }; lock.unlock()
  } }
}
g.wait(); print("ok", files.count)
