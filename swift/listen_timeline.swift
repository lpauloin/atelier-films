// listen_timeline file.wav... : classification of the sound over time (Apple SoundAnalysis, classifier version 1, windows of 2 s
// overlapping by half). Output: lines "file<TAB>t<TAB>class:confidence,..." where t is the start of the window in seconds
// and the classes are the best ones of that window (4 at most, confidence above 0.12). Read by atelier/video/sound_analysis.py.
import Foundation
import SoundAnalysis
import AVFoundation
class O: NSObject, SNResultsObserving { var f = ""
  func request(_ r: SNRequest, didProduce x: SNResult) { guard let c = x as? SNClassificationResult else { return }
    let k = c.classifications.prefix(4).filter { $0.confidence > 0.12 }.map { "\($0.identifier):\(String(format: "%.2f", $0.confidence))" }.joined(separator: ",")
    print("\(f)\t\(String(format: "%.1f", c.timeRange.start.seconds))\t\(k)") } }
for f in CommandLine.arguments.dropFirst() {
  let a = try! SNAudioFileAnalyzer(url: URL(fileURLWithPath: f)), r = try! SNClassifySoundRequest(classifierIdentifier: .version1), o = O(); o.f = (f as NSString).lastPathComponent
  r.windowDuration = CMTime(seconds: 2.0, preferredTimescale: 48000); r.overlapFactor = 0.5
  try! a.add(r, withObserver: o); a.analyze() }
