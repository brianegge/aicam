// Copy completed capture days to the external drive.
//
// macOS blocks launchd jobs from external volumes until the program is given
// Full Disk Access. That is granted to an executable, so a shell or Python
// script would mean granting it to every script that interpreter runs. This is
// compiled so the grant covers one job, and its paths are constants so another
// launchd job cannot point it at other files.
//
// A day gets a marker in capture/.archived/ only after every file in it has
// been read back from the archive and matched. cleanup-capture.sh will not age
// out a day without one. Nothing here deletes captures.

import CryptoKit
import Foundation

#if TESTING
let env = ProcessInfo.processInfo.environment
let captureDir = env["TEST_CAPTURE_DIR"]!
let archiveDir = env["TEST_ARCHIVE_DIR"]!
let mountPoint = env["TEST_MOUNT_POINT"]!
#else
let captureDir = "/Users/claw/aicam-data/capture"
let archiveDir = "/Volumes/clawdata/aicam-capture"
let mountPoint = "/Volumes/clawdata"
#endif
let markerDir = captureDir + "/.archived"

let fm = FileManager.default

struct ArchiveError: Error, CustomStringConvertible {
    let description: String
    init(_ what: String) { description = what }
}

func log(_ message: String) {
    print("\(ISO8601DateFormatter().string(from: Date())) \(message)")
    fflush(stdout)
}

func posixError(_ what: String) -> ArchiveError {
    ArchiveError("\(what): \(String(cString: strerror(errno)))")
}

/// With the drive unplugged the mount point can be left behind as a plain
/// directory, and writing there would fill the internal disk instead.
func requireMounted() throws {
    var fs = statfs()
    guard statfs(mountPoint, &fs) == 0 else { throw posixError(mountPoint) }
    let mountedOn = withUnsafeBytes(of: &fs.f_mntonname) {
        String(cString: $0.bindMemory(to: CChar.self).baseAddress!)
    }
    guard mountedOn == mountPoint else { throw ArchiveError("\(mountPoint) is not mounted") }
}

func digest(_ path: String, uncached: Bool = false) throws -> SHA256.Digest {
    let fd = open(path, O_RDONLY | O_NOFOLLOW)
    guard fd >= 0 else { throw posixError(path) }
    let file = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
    // Read back from the drive, not from the pages just written.
    if uncached { _ = fcntl(fd, F_NOCACHE, 1) }
    var hash = SHA256()
    while let chunk = try file.read(upToCount: 1 << 20), !chunk.isEmpty { hash.update(data: chunk) }
    return hash.finalize()
}

func modified(_ path: String) throws -> Date {
    guard let date = try fm.attributesOfItem(atPath: path)[.modificationDate] as? Date else {
        throw ArchiveError("\(path): no modification date")
    }
    return date
}

/// Returns true when the file had to be copied.
func archiveFile(_ source: String, _ target: String) throws -> Bool {
    let want = try digest(source)
    if fm.fileExists(atPath: target) {
        guard try digest(target, uncached: true) == want else {
            throw ArchiveError("\(target) exists with different content")
        }
        return false
    }
    let partial = target + ".partial"
    if fm.fileExists(atPath: partial) { try fm.removeItem(atPath: partial) }
    try fm.copyItem(atPath: source, toPath: partial)
    let fd = open(partial, O_RDONLY)
    guard fd >= 0 else { throw posixError(partial) }
    let synced = fsync(fd)
    close(fd)
    guard synced == 0 else { throw posixError(partial) }
    guard try digest(partial, uncached: true) == want else {
        throw ArchiveError("\(partial) does not match its source")
    }
    try fm.moveItem(atPath: partial, toPath: target)
    return true
}

func archiveDay(_ day: String) throws {
    let source = "\(captureDir)/\(day)", target = "\(archiveDir)/\(day)"
    let marker = "\(markerDir)/\(day)"
    // A frame can land in a day's directory just after midnight. Redo the day
    // if it changed after the scan its marker records.
    if fm.fileExists(atPath: marker), try modified(source) <= modified(marker) { return }

    let scanned = Date()
    try fm.createDirectory(atPath: target, withIntermediateDirectories: true)
    var copied = 0, total = 0
    for name in try fm.contentsOfDirectory(atPath: source).sorted() {
        let path = "\(source)/\(name)"
        let type = try fm.attributesOfItem(atPath: path)[.type] as? FileAttributeType
        guard type == .typeRegular else { throw ArchiveError("\(path) is not a regular file") }
        if try archiveFile(path, "\(target)/\(name)") { copied += 1 }
        total += 1
    }
    let fd = open(target, O_RDONLY)
    guard fd >= 0 else { throw posixError(target) }
    let flushed = fcntl(fd, F_FULLFSYNC)
    close(fd)
    guard flushed == 0 else { throw posixError("flush \(target)") }

    guard fm.createFile(atPath: marker, contents: nil, attributes: [.modificationDate: scanned]) else {
        throw ArchiveError("cannot write \(marker)")
    }
    try fm.setAttributes([.modificationDate: scanned], ofItemAtPath: marker)
    log("\(day): archived, \(copied) copied, \(total) verified")
}

func isDirectory(_ path: String) -> Bool {
    (try? fm.attributesOfItem(atPath: path)[.type] as? FileAttributeType) == .typeDirectory
}

var failed = false
do {
    try requireMounted()
    // Listing the archive is what macOS refuses without Full Disk Access.
    _ = try fm.contentsOfDirectory(atPath: archiveDir)
    try fm.createDirectory(atPath: markerDir, withIntermediateDirectories: true)

    let format = DateFormatter()
    format.locale = Locale(identifier: "en_US_POSIX")
    format.dateFormat = "yyyyMMdd"
    let today = format.string(from: Date())
    let days = try fm.contentsOfDirectory(atPath: captureDir).filter {
        $0.count == 8 && $0.allSatisfy { ("0"..."9").contains($0) } && $0 < today
            && isDirectory("\(captureDir)/\($0)")
    }
    for day in days.sorted() {
        do { try archiveDay(day) } catch {
            log("ERROR \(day): \(error)")
            failed = true
        }
    }
} catch {
    log("ERROR \(error)")
    failed = true
}
exit(failed ? 1 : 0)
