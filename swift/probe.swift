import CoreGraphics
import Metal
import Foundation
// probe (no argument) : probe that measures the response time of the display (ms) and of the graphics card (ms).
// Output: one line "<display ms> <graphics card ms>", two whole numbers. atelier/render/queue.py runs it every few seconds
// as a watchdog, to cut a render before the screen freezes.
var t = Date(); _ = CGWindowListCopyWindowInfo([.optionOnScreenOnly], kCGNullWindowID); let e = Date().timeIntervalSince(t) * 1000
let d = MTLCreateSystemDefaultDevice()!, q = d.makeCommandQueue()!, b = d.makeBuffer(length: 1 << 20, options: .storageModePrivate)!
t = Date(); let c = q.makeCommandBuffer()!, m = c.makeBlitCommandEncoder()!; m.fill(buffer: b, range: 0..<(1 << 20), value: 1); m.endEncoding(); c.commit(); c.waitUntilCompleted()
print(String(format: "%.0f %.0f", e, Date().timeIntervalSince(t) * 1000))
