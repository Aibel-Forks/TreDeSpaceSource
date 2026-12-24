//! Chunk classification — Phase 1 recon.
//!
//! Chunks are packed without an explicit per-chunk type tag, so we recover a
//! best-guess kind from content. The `LcOpCommonSchemas`/registry chunk lists
//! the operator names that *produced* the chunks (e.g. `LcOpNwdGeometry`,
//! `LcOpNwdLogicalHierarchy`); content sniffing tells us which inflated chunk
//! is which. This is recon scaffolding, refined as each stream is decoded.

use crate::container::Container;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChunkKind {
    /// Many float32 vertex triples in a tight local range, u32 header.
    Geometry,
    /// Logical scene graph: `/path` names + class strings (`Group`, `lcldrvm_*`).
    LogicalHierarchy,
    /// f64-heavy: transforms / bounding boxes (spatial graph or fragments).
    SpatialOrFragments,
    /// The operator/schema name registry (`LcOp*` strings).
    SchemaRegistry,
    /// JSON payload (`{...}`), e.g. the XRef table.
    Json,
    /// Mostly printable text (paths, log lines, light names).
    Text,
    /// Unclassified.
    Unknown,
}

pub struct ChunkInfo {
    pub index: usize,
    pub offset: usize,
    pub compressed_len: usize,
    pub inflated_len: usize,
    pub kind: ChunkKind,
    /// A few representative strings extracted from the chunk.
    pub strings: Vec<String>,
    /// Source loaders named by the chunk's plugin slots (see [`loaders`]).
    pub loaders: Loaders,
}

/// Which source loaders a chunk (or, merged over its chunks, a file) names in
/// its plugin slots — see [`loaders`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Loaders {
    /// A Revit plugin: the file reader `LcNwcLoaderPlugin:lcldrevit` or the
    /// NWC exporter add-in `nwexportrevit`.
    pub revit: bool,
    /// Any other plugin (`LcNwcLoaderPlugin:lcldrvm`, a DWG / 3DS reader,
    /// another exporter …).
    pub other: bool,
    /// The stored-unit codes the File trailers name, one bit per code of
    /// [`NAVISWORKS_UNITS`] (bit k = code k) — see [`loaders`].
    pub units: u16,
}

impl Loaders {
    pub fn merge(self, o: Loaders) -> Loaders {
        Loaders {
            revit: self.revit || o.revit,
            other: self.other || o.other,
            units: self.units | o.units,
        }
    }

    /// The file names a Revit plugin and no other one: all of its geometry
    /// came through the Revit loader (stored in feet).
    pub fn revit_only(self) -> bool {
        self.revit && !self.other
    }

    /// The unit the file's geometry is stored in, when its File trailers name
    /// exactly one: `(name, metres per unit)`. `None` when no trailer carries
    /// a unit word, or when they disagree (a model appended from sources in
    /// different units — whether Navisworks folds those into the stored
    /// coordinates is not known).
    pub fn stored_unit(self) -> Option<(&'static str, f32)> {
        (self.units.count_ones() == 1)
            .then(|| NAVISWORKS_UNITS[self.units.trailing_zeros() as usize])
    }
}

/// Navisworks' `Units` enumeration — the File trailer's unit word is an index
/// into it: `(name, metres per unit)`.
pub const NAVISWORKS_UNITS: [(&str, f32); 11] = [
    ("metres", 1.0),
    ("centimetres", 0.01),
    ("millimetres", 0.001),
    ("feet", 0.3048),
    ("inches", 0.0254),
    ("yards", 0.9144),
    ("kilometres", 1000.0),
    ("miles", 1609.344),
    ("micrometres", 1e-6),
    ("mils", 2.54e-5),
    ("microinches", 2.54e-8),
];

/// The File trailer's word in front of the unit code (448 / 449 / 451 seen —
/// it differs by loader; meaning OPAQUE). The range keeps the trailer apart
/// from an exported NWC's header copy of the plugin slot, which is followed
/// by `[1][1]…` instead.
const TRAILER_TAG: std::ops::RangeInclusive<u32> = 400..=599;

/// The plugin slots of a chunk: `[len u32][ASCII name, NUL-padded to 4]`,
/// 4-byte aligned, the name being either `LcNwcLoaderPlugin:<reader>` (a
/// Navisworks file reader: `lcldrvm`, `lcldrevit`, …) or `nwexport<tool>`
/// (the NWC exporter add-in that ran inside the authoring tool:
/// `nwexportrevit`). Every File node's trailer carries one, in front of the
/// source path — in the `LcOaPartition` metadata chunk and, for the File
/// nodes of a multi-file model, in the hierarchy chunk — and an exported
/// NWC's first chunk repeats it in front of the export options (whose keys,
/// `nwexportrevit_…` / `lcldrevit_…:n`, are not plugin names and are skipped).
///
/// On the sample corpus: 80 trailers of the three Huldra NWDs say `lcldrvm`;
/// the six public Revit files say `lcldrevit` (five) or `nwexportrevit`
/// (`Structural.nwc`). No allocation; one pass over the chunk's words.
///
/// In a File trailer the slot is followed by `[tag][unit][1]`, `unit` being
/// the stored unit as a [`NAVISWORKS_UNITS`] code (collected in
/// [`Loaders::units`]): 0 (metres) on all 80 RVM trailers, 3 (feet) on all
/// six Revit ones, 1 (centimetres) on an Inventor-loader file — the three
/// codes each match the geometry's real unit.
pub fn loaders(data: &[u8]) -> Loaders {
    let mut found = Loaders::default();
    let mut o = 0usize;
    while o + 8 <= data.len() {
        loader_slot(data, o, &mut found);
        o += 4;
    }
    found
}

/// Longest plugin name a slot may carry.
const MAX_LOADER_NAME: usize = 96;

/// Bytes [`loader_slot`] may read from its position on: the length word,
/// the longest name and the File trailer's three words.
const LOADER_REACH: usize = 4 + MAX_LOADER_NAME + 12;

/// One step of [`loaders`]: the slot whose length word is at `o`, if there
/// is one. Reads nothing past `o + LOADER_REACH`.
fn loader_slot(data: &[u8], o: usize, found: &mut Loaders) {
    const READER: &[u8] = b"LcNwcLoaderPlugin:";
    const EXPORTER: &[u8] = b"nwexport";
    const REVIT_READER: &[u8] = b"lcldrevit";
    const REVIT_EXPORTER: &[u8] = b"revit";
    let ident = |s: &[u8], extra: &[u8]| {
        !s.is_empty()
            && s.iter()
                .all(|b| b.is_ascii_alphanumeric() || extra.contains(b))
    };
    let len = u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize;
    let o = o + 4;
    if !(EXPORTER.len() < len && len <= MAX_LOADER_NAME) {
        return;
    }
    let Some(s) = data.get(o..o + len) else {
        return;
    };
    let revit = match (s.strip_prefix(READER), s.strip_prefix(EXPORTER)) {
        (Some(n), _) if ident(n, b"_") => n == REVIT_READER,
        (None, Some(n)) if ident(n, b"") => n == REVIT_EXPORTER,
        _ => return,
    };
    if revit {
        found.revit = true;
    } else {
        found.other = true;
    }
    if let Some(code) = trailer_unit(data, o + len.div_ceil(4) * 4) {
        found.units |= 1 << code;
    }
}

/// The unit code of a File trailer `[tag][unit][1]` starting at `o`, if the
/// words there have that shape and the code is a known unit.
fn trailer_unit(data: &[u8], o: usize) -> Option<u32> {
    let word = |k: usize| {
        data.get(o + 4 * k..o + 4 * k + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let (tag, unit, one) = (word(0)?, word(1)?, word(2)?);
    (TRAILER_TAG.contains(&tag) && one == 1 && (unit as usize) < NAVISWORKS_UNITS.len())
        .then_some(unit)
}

/// Extract NUL/control-delimited printable runs of length ≥ `min_len`.
pub fn extract_strings(data: &[u8], min_len: usize, max_out: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = Vec::new();
    for &b in data {
        if (0x20..0x7f).contains(&b) {
            cur.push(b);
        } else {
            if cur.len() >= min_len {
                out.push(String::from_utf8_lossy(&cur).into_owned());
                if out.len() >= max_out {
                    return out;
                }
            }
            cur.clear();
        }
    }
    if cur.len() >= min_len && out.len() < max_out {
        out.push(String::from_utf8_lossy(&cur).into_owned());
    }
    out
}

/// Structural test for a LogicalHierarchy chunk: header
/// `[n][n × u32][first_id][root_count]` followed by the first node record
/// `[first_id + 1][22 | 53 | 32]…` (leaf name / container name / File node).
/// Catches hierarchies whose strings don't say `lcldrvm_container` — e.g. a
/// multi-file NWD holding only File nodes, whose five `LcOaPartition` class
/// strings used to make it look like the schema registry.
pub fn looks_like_hierarchy(data: &[u8]) -> bool {
    let rd = |o: usize| -> Option<u32> {
        data.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let Some(n) = rd(0).map(|n| n as usize) else {
        return false;
    };
    if n > 100_000 {
        return false;
    }
    let h = 4 + 4 * n;
    match (rd(h), rd(h + 4), rd(h + 8), rd(h + 12)) {
        (Some(first), Some(roots), Some(id), Some(t)) => {
            (1..=10_000).contains(&first)
                && (1..1_000_000).contains(&roots)
                && id == first + 1
                && matches!(t, 22 | 53 | 32)
        }
        _ => false,
    }
}

/// What [`classify`] reads of a chunk: its first bytes, its length and its
/// byte statistics — gathered by [`Sniff`] without holding the payload.
struct ChunkSummary {
    /// The first [`SUMMARY_HEAD`] bytes (fewer when the chunk is shorter).
    head: Vec<u8>,
    len: usize,
    float_ratio: f64,
    printable_ratio: f64,
    f64_world_ratio: f64,
}

fn classify(c: &ChunkSummary, strings: &[String]) -> ChunkKind {
    let joined = strings.join("\n");
    let data = &c.head;
    if data.starts_with(b"{") || data.iter().take(8).any(|&b| b == b'{') && joined.contains("\":") {
        return ChunkKind::Json;
    }
    // Structural detection, restricted to the RVM-loader family (whose node
    // grammar is decoded). Non-RVM hierarchies (DWG/3DS/Revit loaders) also
    // match the header shape, but their node grammar is not ported yet and a
    // partial tree would mislead the linker — they stay undetected for now.
    let rvm_family = joined.contains("lcldrvm_")
        || (joined.contains("LcOaPartition") && joined.to_ascii_lowercase().contains(".rvm"));
    if looks_like_hierarchy(data) && rvm_family {
        return ChunkKind::LogicalHierarchy;
    }
    // The registry lists many LcOp* operator names.
    let lcop = strings
        .iter()
        .filter(|s| s.contains("LcOp") || s.contains("LcOa"))
        .count();
    if lcop >= 5 {
        return ChunkKind::SchemaRegistry;
    }
    // Logical hierarchy: the group/container class `lcldrvm_container` is
    // distinctive to it. (The file-info chunk also carries `/`-paths and other
    // `lcldrvm_*` *property* class names — file_comments, banner, date — so
    // neither a path count nor a bare `lcldrvm_` prefix tells them apart.)
    // TODO: generalise beyond RVM-sourced NWDs (non-RVM class names differ).
    if joined.contains("lcldrvm_container") {
        return ChunkKind::LogicalHierarchy;
    }
    let fr = c.float_ratio;
    let pr = c.printable_ratio;
    // Spatial/fragment streams carry many f64 *world* translations (coords in
    // the tens..hundreds-of-thousands). Geometry uses only small f32 locals, so
    // a high f64-world density distinguishes the two — check it first.
    if c.len > 4096 && c.f64_world_ratio > 0.02 {
        return ChunkKind::SpatialOrFragments;
    }
    if fr > 0.6 {
        return ChunkKind::Geometry;
    }
    if pr > 0.6 {
        return ChunkKind::Text;
    }
    ChunkKind::Unknown
}

/// Bytes of a chunk inflated at a time while it is sniffed.
const SNIFF_BLOCK: usize = 256 << 10;

/// Bytes [`looks_like_hierarchy`] may read: a header of up to 100 000 words
/// plus the first record's four.
const SUMMARY_HEAD: usize = 4 + 4 * 100_000 + 16;

/// Most strings kept per chunk ([`extract_strings`]'s `max_out`).
const SNIFF_STRINGS: usize = 32;

/// A chunk's payload fed in blocks, gathering exactly what [`classify`],
/// [`extract_strings`]`(…, 4, 32)` and [`loaders`] would compute from the
/// whole payload. Its length must be known up front (the window counts of
/// the ratios depend on it).
struct Sniff {
    len: usize,
    fed: usize,
    head: Vec<u8>,
    strings: Vec<String>,
    run: Vec<u8>,
    printable: usize,
    floats: usize,
    worlds: usize,
    /// The bytes of the word being assembled, and how many it has.
    word: [u8; 4],
    word_fill: usize,
    /// Index of the next whole word, and the last whole word seen.
    words: usize,
    prev_word: [u8; 4],
    /// `loaders`' window: input from offset `slot_base` on, scanned up to
    /// `slot_at`.
    slots: Vec<u8>,
    slot_base: usize,
    slot_at: usize,
    loaders: Loaders,
}

impl Sniff {
    fn new(len: usize) -> Sniff {
        Sniff {
            len,
            fed: 0,
            head: Vec::with_capacity(len.min(SUMMARY_HEAD)),
            strings: Vec::new(),
            run: Vec::new(),
            printable: 0,
            floats: 0,
            worlds: 0,
            word: [0; 4],
            word_fill: 0,
            words: 0,
            prev_word: [0; 4],
            slots: Vec::new(),
            slot_base: 0,
            slot_at: 0,
            loaders: Loaders::default(),
        }
    }

    fn feed(&mut self, block: &[u8]) {
        if self.head.len() < SUMMARY_HEAD {
            let take = (SUMMARY_HEAD - self.head.len()).min(block.len());
            self.head.extend_from_slice(&block[..take]);
        }
        for &b in block {
            self.byte(b);
        }
        self.fed += block.len();
        self.slots.extend_from_slice(block);
        self.scan_slots(false);
    }

    fn byte(&mut self, b: u8) {
        if (0x20..0x7f).contains(&b) || b == b'\n' || b == b'\t' {
            self.printable += 1;
        }
        if self.strings.len() < SNIFF_STRINGS {
            if (0x20..0x7f).contains(&b) {
                self.run.push(b);
            } else {
                if self.run.len() >= 4 {
                    self.strings.push(String::from_utf8_lossy(&self.run).into_owned());
                }
                self.run.clear();
            }
        }
        self.word[self.word_fill] = b;
        self.word_fill += 1;
        if self.word_fill == 4 {
            self.word_fill = 0;
            self.whole_word();
        }
    }

    /// Word `self.words` is complete: count it for `float_ratio`, and the
    /// 8-byte window it closes for `f64_world_ratio`.
    fn whole_word(&mut self) {
        let w = self.word;
        let f = f32::from_le_bytes(w);
        if f == 0.0 || (f.is_finite() && (1e-4..1e6).contains(&f.abs())) {
            self.floats += 1;
        }
        let j = self.words;
        if j >= 1 && self.len >= 32 && j - 1 < (self.len - 8) / 4 {
            let mut eight = [0u8; 8];
            eight[..4].copy_from_slice(&self.prev_word);
            eight[4..].copy_from_slice(&w);
            let v = f64::from_le_bytes(eight);
            if v.is_finite() && (10.0..=1.0e6).contains(&v.abs()) {
                self.worlds += 1;
            }
        }
        self.prev_word = w;
        self.words += 1;
    }

    /// Run [`loader_slot`] at every 4-byte step whose reach lies inside the
    /// bytes fed so far (all remaining ones at the end, where the window's
    /// end is the payload's), then drop what no later step can read.
    fn scan_slots(&mut self, end: bool) {
        let have = self.slot_base + self.slots.len();
        while self.slot_at + 8 <= have && (end || self.slot_at + LOADER_REACH <= have) {
            loader_slot(&self.slots, self.slot_at - self.slot_base, &mut self.loaders);
            self.slot_at += 4;
        }
        let drop = self.slot_at - self.slot_base;
        if drop > 0 && drop >= self.slots.len() / 2 {
            self.slots.drain(..drop);
            self.slot_base = self.slot_at;
        }
    }

    fn finish(mut self) -> (ChunkSummary, Vec<String>, Loaders) {
        debug_assert_eq!(self.fed, self.len);
        if self.strings.len() < SNIFF_STRINGS && self.run.len() >= 4 {
            self.strings.push(String::from_utf8_lossy(&self.run).into_owned());
        }
        self.scan_slots(true);
        let len = self.len;
        let ratio = |good: usize, n: usize| good as f64 / n as f64;
        let summary = ChunkSummary {
            float_ratio: if len < 16 { 0.0 } else { ratio(self.floats, len / 4) },
            printable_ratio: if len == 0 { 0.0 } else { ratio(self.printable, len) },
            f64_world_ratio: if len < 32 { 0.0 } else { ratio(self.worlds, (len - 8) / 4) },
            head: self.head,
            len,
        };
        (summary, self.strings, self.loaders)
    }
}

/// Classify every chunk in a container.
pub fn classify_all(c: &Container) -> Vec<ChunkInfo> {
    classify_except(c, &[])
}

/// [`classify_all`], but the chunks listed in `geometry` (sorted indices —
/// the geometry chain pinned by [`geometry_chunks_by_index`]) are labelled
/// `Geometry` WITHOUT being inflated or sniffed: they are the byte bulk of a
/// model and their kind is already known exactly. The rest are classified in
/// parallel. Each chunk is streamed through a [`Sniff`], so even the
/// placement stream — hundreds of MB inflated on a large model — is never
/// held whole (wasm memory never shrinks: one such chunk would set every
/// worker's memory floor for the rest of the import).
pub fn classify_except(c: &Container, geometry: &[usize]) -> Vec<ChunkInfo> {
    let one = |index: usize| -> ChunkInfo {
        let ch = &c.chunks[index];
        let (kind, strings, loaders) = if geometry.binary_search(&index).is_ok() {
            (ChunkKind::Geometry, Vec::new(), Loaders::default())
        } else {
            let mut sniff = Sniff::new(ch.inflated_len);
            if !c.stream(index, SNIFF_BLOCK, |b| sniff.feed(b)) {
                // not a clean stream: sniff what `data` returns instead
                let data = c.data(index);
                sniff = Sniff::new(data.len());
                sniff.feed(&data);
            }
            let (summary, strings, loaders) = sniff.finish();
            (classify(&summary, &strings), strings, loaders)
        };
        ChunkInfo {
            index,
            offset: ch.offset,
            compressed_len: ch.compressed_len,
            inflated_len: ch.inflated_len,
            kind,
            strings,
            loaders,
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        (0..c.chunks.len()).into_par_iter().map(one).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        (0..c.chunks.len()).map(one).collect()
    }
}

/// Locate the GEOMETRY chunks authoritatively via the geometry SIZE-INDEX
/// chunk: a small chunk laid out `[record_count][nchunks][nchunks × COMPRESSED
/// chunk sizes][record_count × inflated record sizes]` that immediately FOLLOWS
/// the geometry chunk chain. Its compressed-size list is matched against the
/// container's actual chunk sizes, which pins the geometry chunks exactly —
/// robust across writers (RVM/DWG/LightWorks; content heuristics are not).
/// Returns the geometry chunk indices (in order) plus the per-record inflated
/// sizes from the index. `None` = no index found (caller falls back to the
/// `ChunkKind::Geometry` heuristic).
pub fn geometry_chunks_by_index(c: &Container) -> Option<(Vec<usize>, Vec<u32>)> {
    let rd = |d: &[u8], o: usize| -> Option<u32> {
        d.get(o..o + 4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    for (ci, ch) in c.chunks.iter().enumerate() {
        if ch.inflated_len < 16 {
            continue;
        }
        // Sniff the two header words first (inflating 8 bytes, not the
        // chunk): nearly every chunk is rejected here.
        let h = c.head(ci, 8);
        let (Some(count), Some(nchunks)) = (rd(&h, 0), rd(&h, 4)) else {
            continue;
        };
        let (count, nchunks) = (count as usize, nchunks as usize);
        // No fixed caps on the counts: a 170 MB plant model has ~4 700
        // geometry chunks and well over a million records. The checks below
        // (exact compressed sizes of the preceding chunks, record sizes
        // summing to their inflated total) are what make a match certain.
        if count == 0 || nchunks == 0 || nchunks > ci {
            continue;
        }
        if (ch.inflated_len as u64) < 8 + 4 * nchunks as u64 + 4 * count as u64 {
            continue;
        }
        let d = &c.data(ci);
        if d.len() < 8 + 4 * nchunks + 4 * count {
            continue;
        }
        // The nchunks entries must equal the compressed sizes of the chunks
        // immediately preceding this one, in order. Two writer conventions:
        // the zlib-consumed byte count (RVM back-to-back layout), or the
        // ON-DISK span to the next chunk (lichunk-007, which counts the
        // inter-chunk metadata bytes too).
        let start = ci - nchunks;
        let ok = (0..nchunks).all(|k| {
            let want = rd(d, 8 + 4 * k).map(|v| v as usize);
            let consumed = c.chunks[start + k].compressed_len;
            let span = c.chunks[start + k + 1].offset - c.chunks[start + k].offset;
            want == Some(consumed) || want == Some(span)
        });
        if !ok {
            continue;
        }
        // Record sizes must sum to the total inflated geometry bytes.
        let total: u64 = (0..count)
            .filter_map(|k| rd(d, 8 + 4 * nchunks + 4 * k).map(|v| v as u64))
            .sum();
        let inflated: u64 = (start..ci).map(|k| c.chunks[k].inflated_len as u64).sum();
        if total != inflated {
            continue;
        }
        let sizes: Vec<u32> = (0..count)
            .filter_map(|k| rd(d, 8 + 4 * nchunks + 4 * k))
            .collect();
        return Some(((start..ci).collect(), sizes));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{loaders, Loaders};

    mod sniff {
        use super::super::{extract_strings, loaders, looks_like_hierarchy, Sniff, SUMMARY_HEAD};

        /// Fraction of bytes that are printable ASCII.
        fn printable_ratio(data: &[u8]) -> f64 {
            if data.is_empty() {
                return 0.0;
            }
            let p = data
                .iter()
                .filter(|&&b| (0x20..0x7f).contains(&b) || b == b'\n' || b == b'\t')
                .count();
            p as f64 / data.len() as f64
        }

        /// Fraction of 4-byte windows that parse as a "plausible model" float32
        /// (finite, |x| in [1e-4, 1e6] or exactly 0).
        fn float_ratio(data: &[u8]) -> f64 {
            if data.len() < 16 {
                return 0.0;
            }
            let n = data.len() / 4;
            let mut good = 0usize;
            for i in 0..n {
                let f = f32::from_le_bytes([
                    data[i * 4],
                    data[i * 4 + 1],
                    data[i * 4 + 2],
                    data[i * 4 + 3],
                ]);
                if f == 0.0 || (f.is_finite() && (1e-4..1e6).contains(&f.abs())) {
                    good += 1;
                }
            }
            good as f64 / n as f64
        }

        /// Fraction of 8-byte windows that parse as a finite f64 "world coordinate"
        /// (|x| in [10, 1e6]) — distinctive of the spatial/fragment transform stream.
        fn f64_world_ratio(data: &[u8]) -> f64 {
            if data.len() < 32 {
                return 0.0;
            }
            let n = (data.len() - 8) / 4; // 4-byte-aligned starts
            let mut good = 0usize;
            for i in 0..n {
                let o = i * 4;
                let v = f64::from_le_bytes(data[o..o + 8].try_into().unwrap());
                if v.is_finite() && (10.0..=1.0e6).contains(&v.abs()) {
                    good += 1;
                }
            }
            good as f64 / n as f64
        }

        /// Deterministic pseudo-random bytes (xorshift).
        fn noise(n: usize, seed: u64) -> Vec<u8> {
            let mut x = seed | 1;
            (0..n)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect()
        }

        /// A payload mixing everything the classifier looks at: text runs,
        /// f32 locals, f64 world coordinates, plugin slots with trailers, and
        /// noise — at lengths that are not multiples of 4.
        fn payload(n: usize, seed: u64) -> Vec<u8> {
            let mut v = Vec::new();
            v.extend_from_slice(b"\0LcOpNwdGeometry\0lcldrvm_container\0/AB-12 path\0");
            for k in 0..200u32 {
                v.extend_from_slice(&(k as f32 * 0.25).to_le_bytes());
                v.extend_from_slice(&(1000.0 + k as f64).to_le_bytes());
            }
            for name in ["LcNwcLoaderPlugin:lcldrevit", "nwexportrevit", "LcNwcLoaderPlugin:lcldrvm"] {
                v.extend_from_slice(&(name.len() as u32).to_le_bytes());
                v.extend_from_slice(name.as_bytes());
                v.resize(v.len().div_ceil(4) * 4, 0);
                for w in [449u32, 3, 1] {
                    v.extend_from_slice(&w.to_le_bytes());
                }
                v.extend_from_slice(&noise(3, seed));
            }
            while v.len() < n {
                v.extend_from_slice(&noise(97, seed ^ v.len() as u64));
                v.extend_from_slice(b"printable text run\n");
            }
            v.truncate(n);
            v
        }

        #[test]
        fn streamed_sniff_equals_the_whole_payload_functions() {
            for (n, seed) in [(0, 1), (7, 2), (31, 3), (33, 4), (4097, 5), (70_001, 6), (SUMMARY_HEAD + 5, 7)] {
                let data = payload(n, seed);
                for block in [1, 3, 4, 64, 1000, 65_536, n.max(1)] {
                    let mut s = Sniff::new(data.len());
                    for piece in data.chunks(block) {
                        s.feed(piece);
                    }
                    let (sum, strings, found) = s.finish();
                    assert_eq!(strings, extract_strings(&data, 4, 32), "n={n} block={block}");
                    assert_eq!(found, loaders(&data), "n={n} block={block}");
                    assert_eq!(sum.len, data.len());
                    assert_eq!(sum.head, data[..data.len().min(SUMMARY_HEAD)]);
                    assert_eq!(looks_like_hierarchy(&sum.head), looks_like_hierarchy(&data));
                    assert_eq!(sum.float_ratio.to_bits(), float_ratio(&data).to_bits());
                    assert_eq!(sum.printable_ratio.to_bits(), printable_ratio(&data).to_bits());
                    assert_eq!(sum.f64_world_ratio.to_bits(), f64_world_ratio(&data).to_bits());
                }
            }
        }
    }

    /// `[len][name, NUL-padded to 4]` behind `lead` bytes of other data.
    fn slot(lead: usize, name: &str) -> Vec<u8> {
        let mut v = vec![0u8; lead];
        v.extend_from_slice(&(name.len() as u32).to_le_bytes());
        v.extend_from_slice(name.as_bytes());
        v.resize(v.len().div_ceil(4) * 4 + 12, 0);
        v
    }

    #[test]
    fn plugin_slots_name_the_loader() {
        let revit = Loaders {
            revit: true,
            ..Loaders::default()
        };
        let other = Loaders {
            other: true,
            ..Loaders::default()
        };
        assert_eq!(loaders(&slot(8, "LcNwcLoaderPlugin:lcldrevit")), revit);
        assert_eq!(loaders(&slot(72, "nwexportrevit")), revit);
        assert_eq!(loaders(&slot(8, "LcNwcLoaderPlugin:lcldrvm")), other);
        assert_eq!(loaders(&slot(8, "LcNwcLoaderPlugin:lcldwg")), other);
        assert!(revit.revit_only() && !other.revit_only());
        assert!(!revit.merge(other).revit_only());
        // Not plugin slots: export-option keys, a wrong length word, an
        // unaligned string, a truncated chunk, nothing at all.
        let none = Loaders::default();
        assert_eq!(loaders(&slot(8, "nwexportrevit_element_params")), none);
        assert_eq!(loaders(&slot(8, "lcldrevit_extract_section:0")), none);
        assert_eq!(loaders(&slot(6, "LcNwcLoaderPlugin:lcldrevit")), none);
        let mut bad = slot(8, "LcNwcLoaderPlugin:lcldrevit");
        bad[8] += 1;
        assert_eq!(loaders(&bad), none);
        let cut = slot(8, "LcNwcLoaderPlugin:lcldrevit");
        assert_eq!(loaders(&cut[..20]), none);
        assert_eq!(loaders(&[]), none);
        assert_eq!(loaders(&[0xff; 7]), none);
        assert!(!none.revit_only());
    }

    /// A plugin slot followed by `[tag][unit][1]`, as in a File trailer.
    fn trailer(name: &str, tag: u32, unit: u32) -> Vec<u8> {
        let mut v = slot(8, name);
        let at = v.len() - 12;
        for (k, w) in [tag, unit, 1].into_iter().enumerate() {
            v[at + 4 * k..at + 4 * k + 4].copy_from_slice(&w.to_le_bytes());
        }
        v
    }

    #[test]
    fn file_trailers_name_the_stored_unit() {
        let unit = |b: &[u8]| loaders(b).stored_unit();
        assert_eq!(
            unit(&trailer("LcNwcLoaderPlugin:lcldrvm", 449, 0)),
            Some(("metres", 1.0))
        );
        assert_eq!(
            unit(&trailer("LcNwcLoaderPlugin:lcldinv", 451, 1)),
            Some(("centimetres", 0.01))
        );
        assert_eq!(
            unit(&trailer("LcNwcLoaderPlugin:lcldrevit", 448, 3)),
            Some(("feet", 0.3048))
        );
        // Not a trailer: no slot, an NWC header copy `[1][1]…`, a missing
        // `[1]`, an unknown unit code, a chunk cut short.
        assert_eq!(unit(&slot(8, "LcNwcLoaderPlugin:lcldrvm")), None);
        assert_eq!(unit(&trailer("LcNwcLoaderPlugin:lcldrevit", 1, 1)), None);
        let mut no_one = trailer("LcNwcLoaderPlugin:lcldrvm", 449, 0);
        let end = no_one.len();
        no_one[end - 4] = 2;
        assert_eq!(unit(&no_one), None);
        assert_eq!(unit(&trailer("LcNwcLoaderPlugin:lcldrvm", 449, 11)), None);
        let cut = trailer("LcNwcLoaderPlugin:lcldinv", 451, 1);
        assert_eq!(unit(&cut[..cut.len() - 4]), None);
        // Trailers that agree name their unit; trailers that disagree, none.
        let cm = loaders(&trailer("LcNwcLoaderPlugin:lcldinv", 451, 1));
        let m = loaders(&trailer("LcNwcLoaderPlugin:lcldrvm", 449, 0));
        assert_eq!(cm.merge(cm).stored_unit(), Some(("centimetres", 0.01)));
        assert_eq!(cm.merge(m).stored_unit(), None);
    }
}
