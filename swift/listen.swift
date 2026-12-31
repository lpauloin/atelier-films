// listen file.wav... : what a sound file contains, as a whole (Apple SoundAnalysis, classifier version 1, windows of 2 s).
// Output: one line per file, "<file name> class NN%, class NN%, ..." : the 12 classes heard most often, each with the
// share of the windows in which its confidence is above 0.15. See listen_timeline for the same classification over time.
import Foundation
import SoundAnalysis
import AVFoundation
class O: NSObject, SNResultsObserving { var t: [String: Double] = [:]; var n = 0.0
  func request(_ r: SNRequest, didProduce x: SNResult) { guard let c = x as? SNClassificationResult else { return }; n += 1
    for k in c.classifications where k.confidence > 0.15 { t[k.identifier, default: 0] += 1 } } }
for f in CommandLine.arguments.dropFirst() {
  let a = try! SNAudioFileAnalyzer(url: URL(fileURLWithPath: f)), r = try! SNClassifySoundRequest(classifierIdentifier: .version1), o = O()
  r.windowDuration = CMTime(seconds: 2, preferredTimescale: 1000); try! a.add(r, withObserver: o); a.analyze()
  print((f as NSString).lastPathComponent, o.t.sorted { $0.value > $1.value }.prefix(12).map { "\($0.key) \(Int($0.value / o.n * 100))%" }.joined(separator: ", "))
}
