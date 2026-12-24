//! The typed meta of a unit: the records of the runtime's door headers, member for member. A count the header carries beside a list
//! (`n_slots`, `rank`, `n_axes`, ...) is the list's length here; a member that may be absent is an `Option` or an empty list; a
//! closed set is an enum whose discriminants are the header's values. The same declaration gives the answer's JSON, so the records
//! cross the wire as they are, and the C source of the meta is written from them (see `meta_c`). The C source names the members it
//! writes one by one, so a member the header has no counterpart of (a fact the answer states for its reader) is documented as such
//! and stays out of the C source and of its header comparison.
use super::request::{int_of, text_of, wrong, Keys};
use aether_contract::json::Json;
use aether_contract::refuse::{unknown, Refusal};

/// A value of a record: how it is written as JSON and read back. `None` stands for a key that is missing or null.
pub trait Wire: Sized {
    /// The value as JSON.
    fn put(&self) -> Json;
    /// The value read back from the member `key`; a type that cannot be absent refuses a missing member.
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal>;
}

/// The present value of a member.
fn present<'a>(json: Option<&'a Json>, key: &str) -> Result<&'a Json, Refusal> {
    json.ok_or_else(|| wrong(key, "missing"))
}

/// A whole number of a type, refused when it does not fit.
fn fits<T: TryFrom<i64>>(json: Option<&Json>, key: &str) -> Result<T, Refusal> {
    T::try_from(int_of(present(json, key)?, key)?).map_err(|_| wrong(key, "out of range"))
}

impl Wire for i64 {
    fn put(&self) -> Json {
        Json::Num(self.to_string())
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        fits(json, key)
    }
}
impl Wire for i32 {
    fn put(&self) -> Json {
        Json::Num(self.to_string())
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        fits(json, key)
    }
}
impl Wire for u32 {
    fn put(&self) -> Json {
        Json::Num(self.to_string())
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        fits(json, key)
    }
}
impl Wire for usize {
    fn put(&self) -> Json {
        Json::Num(self.to_string())
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        fits(json, key)
    }
}
impl Wire for f64 {
    fn put(&self) -> Json {
        Json::Num(self.to_string())
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        match present(json, key)? {
            Json::Num(n) => n.parse().map_err(|_| wrong(key, "not a number")),
            _ => Err(wrong(key, "not a number")),
        }
    }
}
impl Wire for bool {
    fn put(&self) -> Json {
        Json::Bool(*self)
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        match present(json, key)? {
            Json::Bool(flag) => Ok(*flag),
            _ => Err(wrong(key, "not a flag")),
        }
    }
}
impl Wire for String {
    fn put(&self) -> Json {
        Json::Str(self.clone())
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        text_of(present(json, key)?, key)
    }
}
impl<T: Wire> Wire for Option<T> {
    fn put(&self) -> Json {
        self.as_ref().map_or(Json::Null, Wire::put)
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        json.filter(|j| **j != Json::Null)
            .map(|j| T::get(Some(j), key))
            .transpose()
    }
}
impl<T: Wire> Wire for Vec<T> {
    fn put(&self) -> Json {
        Json::Arr(self.iter().map(Wire::put).collect())
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        present(json, key)?
            .arr()
            .iter()
            .map(|item| T::get(Some(item), key))
            .collect()
    }
}

/// A record: the struct, its JSON both ways (a closed schema: a key nobody asked for is refused by name).
macro_rules! record {
    ($(#[$doc:meta])* pub struct $name:ident { $($(#[$fdoc:meta])* pub $field:ident: $ty:ty,)* }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Default, PartialEq)]
        pub struct $name {
            $($(#[$fdoc])* pub $field: $ty,)*
        }
        impl Wire for $name {
            fn put(&self) -> Json {
                Json::Obj(vec![$((stringify!($field).to_string(), self.$field.put()),)*])
            }
            fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
                let mut keys = Keys::of(present(json, key)?, stringify!($name))?;
                let found = $name {
                    $($field: <$ty as Wire>::get(keys.opt(stringify!($field)), stringify!($field))?,)*
                };
                keys.done()?;
                Ok(found)
            }
        }
    };
}

/// A closed set: its members with the header's value and macro name; written as JSON by member name.
macro_rules! closed {
    ($(#[$doc:meta])* pub enum $name:ident { $($(#[$vdoc:meta])* $variant:ident = $value:literal => $c:literal,)* }) => {
        $(#[$doc])*
        #[derive(Debug, Clone, Copy, PartialEq)]
        pub enum $name {
            $($(#[$vdoc])* $variant = $value,)*
        }
        impl $name {
            /// Every member, in the header's order.
            pub const ALL: &'static [$name] = &[$($name::$variant,)*];
            /// The header's macro name of the member.
            pub fn c_name(self) -> &'static str {
                match self {
                    $($name::$variant => $c,)*
                }
            }
        }
        impl Default for $name {
            fn default() -> Self {
                $name::ALL[0]
            }
        }
        impl Wire for $name {
            fn put(&self) -> Json {
                Json::Str(format!("{self:?}"))
            }
            fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
                let name = text_of(present(json, key)?, key)?;
                $name::ALL
                    .iter()
                    .find(|member| format!("{member:?}") == name)
                    .copied()
                    .ok_or_else(|| unknown(format!("member {name} of {key}")))
            }
        }
    };
}

closed! {
    /// How a unit is loaded and launched.
    pub enum Pattern { /** The serial entry over samples. */ Pure = 0 => "EG_PATTERN_PURE", }
}
closed! {
    /// What `Real` is on the wire.
    pub enum Precision {
        /** 64-bit floats. */ Float64 = 0 => "EG_PRECISION_FLOAT64",
        /** 32-bit floats. */ Float32 = 1 => "EG_PRECISION_FLOAT32",
        /** The emulated precision. */ Emulated = 2 => "EG_PRECISION_EMULATED",
    }
}
closed! {
    /// What a slot holds.
    pub enum SlotRole {
        /** A plane read and written in place. */ Mutable = 0 => "EG_ROLE_MUTABLE",
        /** A plane read per sample, whatever the rank of its value: the slot's shape says it. */ PlaneIn = 1 => "EG_ROLE_PLANE_IN",
        /** A table indexed at run time. */ Lookup = 3 => "EG_ROLE_LOOKUP",
        /** A plane the unit writes. */ PlaneOut = 4 => "EG_ROLE_PLANE_OUT",
        /** One value for all samples. */ Uniform = 5 => "EG_ROLE_UNIFORM",
        /** The mask that marks a sample finished. */ Terminated = 8 => "EG_ROLE_TERMINATED",
        /** Several values per sample in. */ WideIn = 9 => "EG_ROLE_WIDE_IN",
        /** The sample count. */ Nsamples = 10 => "EG_ROLE_NSAMPLES",
        /** A plain output plane. */ Out = 11 => "EG_ROLE_OUT",
        /** The extent of one runtime axis of a plane, passed by value. */ Extent = 12 => "EG_ROLE_EXTENT",
    }
}
closed! {
    /// The element type of a slot on the wire, at its real width.
    pub enum WireDtype {
        /** The unit's scalar type. */ Real = 0 => "EG_DTYPE_REAL",
        /** Signed 64-bit. */ Int64 = 1 => "EG_DTYPE_INT64",
        /** Signed 32-bit. */ Int32 = 2 => "EG_DTYPE_INT32",
        /** Unsigned 32-bit. */ Uint32 = 3 => "EG_DTYPE_UINT32",
        /** A flag. */ Bool = 4 => "EG_DTYPE_BOOL",
        /** A partial sum of an emulated unit. */ EmulatedPartial = 5 => "EG_DTYPE_EMULATED_PARTIAL",
        /** Unsigned 64-bit. */ Uint64 = 6 => "EG_DTYPE_UINT64",
    }
}
impl WireDtype {
    /// The wire of the IR integer dtype `dtype` and its width in bytes, from the row of the contract's integer table: the one
    /// place the lowering learns the width of an integer. None for a dtype that is not an integer, and for a row no wire type
    /// holds.
    pub(crate) fn of_integer(dtype: &str) -> Option<(Self, i64)> {
        let row = rcore::integers::of(dtype)?;
        let wire = match (row.bits, row.signed) {
            (32, true) => Self::Int32,
            (64, true) => Self::Int64,
            (32, false) => Self::Uint32,
            (64, false) => Self::Uint64,
            _ => return None,
        };
        Some((wire, i64::from(row.bits / 8)))
    }

    /// The word of the element type as a scratch plane and a description state it (`real` for the unit's scalar type): the one
    /// place a wire dtype is named in words.
    pub(crate) fn word(self) -> &'static str {
        match self {
            Self::Real => "real",
            Self::Int64 => "int64",
            Self::Int32 => "int32",
            Self::Uint32 => "uint32",
            Self::Uint64 => "uint64",
            Self::Bool => "bool",
            Self::EmulatedPartial => "emulated_partial",
        }
    }

    /// The wire dtype [`WireDtype::word`] names `word`.
    pub(crate) fn of_word(word: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|dtype| dtype.word() == word)
    }

    /// The fill of a plane of this unsigned dtype that holds all ones (the largest sample number, claimed by no sample), as the
    /// 64-bit signed fill of the wire holds it: the unsigned value itself at 32 bits, and at 64 bits the same bits, which read
    /// back as -1 in the signed field. None for a dtype that is no unsigned integer.
    pub(crate) fn all_ones(self) -> Option<i64> {
        match self {
            Self::Uint32 => Some(i64::from(u32::MAX)),
            Self::Uint64 => Some(i64::from_ne_bytes(u64::MAX.to_ne_bytes())),
            _ => None,
        }
    }
}
closed! {
    /// How a unit's loads and stores relate samples.
    pub enum Access {
        /** Each sample touches its own position. */ SampleLocal = 0 => "EG_ACCESS_SAMPLE_LOCAL",
        /** A sample reads other samples' positions. */ CrossSampleRead = 1 => "EG_ACCESS_CROSS_SAMPLE_READ",
        /** A sample writes other samples' positions. */ CrossSampleWrite = 2 => "EG_ACCESS_CROSS_SAMPLE_WRITE",
    }
}
closed! {
    /// What the unit of a stage ranges over.
    pub enum StageSpace {
        /** The samples of the launch. */ Samples = 0 => "EG_STAGE_SAMPLES",
        /** The run, once, after the cells it reads are folded. */ Run = 1 => "EG_STAGE_RUN",
        /** The keys of a keyed plane, once each, after the plane is folded. */ Keys = 2 => "EG_STAGE_KEYS",
    }
}
closed! {
    /// What one block of a team stage's launch stands for.
    pub enum TeamGrid {
        /** Lanes. */ Lanes = 0 => "EG_GRID_LANES",
        /** Keys of a keyed plane. */ Keys = 1 => "EG_GRID_KEYS",
        /** Sample chunks of an ordered scatter. */ Chunks = 2 => "EG_GRID_CHUNKS",
        /** The cells of the scatter's target. */ Targets = 3 => "EG_GRID_TARGETS",
    }
}
closed! {
    /// What one slice of a team plane stands for.
    pub enum PlaneUnit {
        /** One per sample. */ Sample = 0 => "EG_UNIT_SAMPLE",
        /** One per key. */ Key = 1 => "EG_UNIT_KEY",
        /** Chunks times the cells of a target. */ Target = 2 => "EG_UNIT_TARGET",
        /** One for the whole launch. */ Once = 3 => "EG_UNIT_ONCE",
    }
}
closed! {
    /// Which lanes make up one group.
    pub enum GroupMembership {
        /** Consecutive lanes, a fixed number of them. */ Count = 0 => "EG_GROUP_COUNT",
        /** All lanes along named sample axes. */ Axes = 1 => "EG_GROUP_AXES",
        /** The lanes whose key is equal. */ Key = 2 => "EG_GROUP_KEY",
    }
}
closed! {
    /// Where a group's scratch plane lives.
    pub enum ScratchRealisation {
        /** An array of the unit's own text, on the stack of the thread that runs the group. */ Local = 0 => "EG_SCRATCH_LOCAL",
        /** A plane the runtime makes at the plan's creation, read through a slot. */ Plane = 1 => "EG_SCRATCH_PLANE",
    }
}
closed! {
    /// Whose memory a group's scratch entry is.
    pub enum ScratchKind {
        /** A scratch plane the author declared. */ Authored = 0 => "EG_SCRATCH_AUTHORED",
        /** The array that holds the operands of a group-wide reduce or scan, one per lane of the group. */ Work = 1 => "EG_SCRATCH_WORK",
    }
}
closed! {
    /// The shape of a plane the runtime makes.
    pub enum PlaneLayout {
        /** `(size * units,)`. */ Flat = 0 => "EG_LAYOUT_FLAT",
        /** `(size, units)`. */ PlaneMajor = 1 => "EG_LAYOUT_PLANE_MAJOR",
    }
}
closed! {
    /// Whether a plane holds a placed wide value.
    pub enum WideLayout {
        /** Not a wide value. */ None = 0 => "EG_WIDE_NONE",
        /** The scratch of a placed wide value, tiled by warp (value 1 is retired). */ WarpTiled = 2 => "EG_WIDE_WARP_TILED",
    }
}
closed! {
    /// A dispatch group's strategy.
    pub enum DispatchStrategy {
        /** Predicated branches. */ Predicated = 0 => "EG_DISPATCH_PREDICATED",
        /** A switch. */ Switch = 1 => "EG_DISPATCH_SWITCH",
        /** A segmented split. */ Segmented = 2 => "EG_DISPATCH_SEGMENTED",
        /** Decided at run time. */ Auto = 3 => "EG_DISPATCH_AUTO",
    }
}
closed! {
    /// The batch a steps-reverse row is measured in.
    pub enum StepsRegime {
        /** The sample count. */ Samples = 0 => "EG_REGIME_SAMPLES",
        /** The samples per resident thread. */ PerResident = 1 => "EG_REGIME_PER_RESIDENT",
    }
}
closed! {
    /// The fold of a cell.
    pub enum ReduceOp {
        /** Sum. */ Sum = 0 => "EG_REDUCE_SUM",
        /** Maximum. */ Max = 1 => "EG_REDUCE_MAX",
        /** Minimum. */ Min = 2 => "EG_REDUCE_MIN",
        /** All, over a mask. */ All = 3 => "EG_REDUCE_ALL",
    }
}

/// The flag bits of a slot, with the header's macro names.
pub const SLOT_FLAGS: [(u32, &str); 5] = [
    (1 << 0, "EG_SLOT_PRIOR"),
    (1 << 1, "EG_SLOT_PARAM_PLANE"),
    (1 << 2, "EG_SLOT_GATHER"),
    (1 << 3, "EG_SLOT_SHARED"),
    (1 << 4, "EG_SLOT_ZEROED"),
];
/// The flag of a slot the body reads before writing it: a caller must give it an initial value (the door validates the bit and does
/// not act on it).
pub const SLOT_PRIOR: u32 = 1 << 0;
/// The flag of a lookup slot that is a parameter read at index 0 only: its gradient is the sum over samples into that one cell.
pub const SLOT_PARAM_PLANE: u32 = 1 << 1;
/// The flag of a parameter plane with no sample axis.
pub const SLOT_SHARED: u32 = 1 << 3;
/// The flag of a written plane the runtime zeroes before the run (an accumulate target): its handle counts the plane's own elements.
pub const SLOT_ZEROED: u32 = 1 << 4;
/// The slot flag of a matrix plane the unit reads only at sample indices.
pub const SLOT_GATHER: u32 = 1 << 2;
/// The flag bits of a unit record, with the header's macro names.
pub const UNIT_FLAGS: [(u32, &str); 2] = [
    (UNIT_CALLER_CARDS, "EG_UNIT_CALLER_CARDS"),
    (UNIT_CHECKED, "EG_UNIT_CHECKED"),
];
/// The flag of a unit whose generated map read is range-checked: it states the slot of the fault cells the door makes.
pub const UNIT_CHECKED: u32 = 1 << 1;
/// The flag of a unit lowered under data documents the caller stated, not the ones the library ships.
pub const UNIT_CALLER_CARDS: u32 = 1 << 0;
/// The flag bits of a branch cost record that this library states, with the header's macro names.
pub const BRANCH_FLAGS: [(u32, &str); 2] = [
    (BRANCH_HAS_STORES, "EG_BRANCH_HAS_STORES"),
    (BRANCH_UNPRICED, "EG_BRANCH_UNPRICED"),
];
/// The flag of a branch cost whose `stores` is stated.
pub const BRANCH_HAS_STORES: u32 = 1 << 1;
/// The flag of a branch cost whose counts are not its price: the branch holds a loop with a run-time bound and no maximum.
pub const BRANCH_UNPRICED: u32 = 1 << 3;
/// The flag bits of a finish record, with the header's macro names.
pub const FINISH_FLAGS: [(u32, &str); 1] = [(FINISH_ENTRY_COUNTS, "EG_FINISH_ENTRY_COUNTS")];
/// The flag of a finishing unit whose fast entries count the samples finished on entry.
pub const FINISH_ENTRY_COUNTS: u32 = 1 << 0;
/// The name of the one function a unit library exports.
pub const LIBRARY_META_SYMBOL: &str = "eg_unit_library_meta";

/// The two symbols a unit library defines for the device image of the unit `unit`: the image bytes and their length. The unit's
/// meta names them (`device_image`, `device_image_size`) and the link defines them, so both read them from here.
#[must_use]
pub fn image_symbols(unit: &str) -> (String, String) {
    (format!("{unit}__image"), format!("{unit}__image_size"))
}

record! {
    /// A unit named by its name and digest.
    pub struct UnitRef {
        /// The unit's name.
        pub name: String,
        /// The digest: 64 hex digits, the 32 bytes of the unit's canonical walk digest.
        pub digest: String,
    }
}
record! {
    /// One argument slot of a unit's entry; its position in the list is the slot's index.
    pub struct Slot {
        /// The slot's flag bits.
        pub flags: u32,
        /// What the slot holds.
        pub role: SlotRole,
        /// The element type on the wire.
        pub dtype: WireDtype,
        /// An adjoint plane sized like this lookup slot.
        pub like_slot: Option<usize>,
        /// The sample axes a gathered matrix varies along (one flag per axis); the slot is gathered when present.
        pub gather: Option<Vec<bool>>,
        /// The extents of one sample's component; the rank is its length.
        pub shape: Vec<i64>,
        /// The declared name.
        pub name: String,
        /// How the slot crosses the launch boundary: `GRefMirror`, `ScalarHandle` or `value`, from the writers' one table of roles.
        /// Stated in the answer's JSON only: the C record of the header has no such member, and `meta_c` does not write it.
        pub mirror: String,
        /// Whether the kernel writes the slot: a mutable, output, wide output or accumulated plane, or the mask of finished samples.
        /// Stated in the answer's JSON only, like `mirror`.
        pub written: bool,
    }
}
record! {
    /// A companion plane of a compensated keyed sum.
    pub struct Companion {
        /// The companion's slot.
        pub slot: usize,
        /// The slot it compensates.
        pub target_slot: usize,
    }
}
record! {
    /// A one-element plane that counts the appends into another plane. Stated in the answer's JSON only, like the slot's
    /// `mirror`: the C record of the header has no such member, and `meta_c` does not write it.
    pub struct Counted {
        /// The count's slot.
        pub slot: usize,
        /// The slot of the appended plane it counts.
        pub of_slot: usize,
    }
}
record! {
    /// A plane of winner samples: for each element of another plane, the sample whose value a minimum or maximum taken in sample order
    /// kept, as an unsigned sample number, all ones for none. Stated in the answer's JSON only, like `Counted`.
    pub struct Ranked {
        /// The slot of the plane of samples.
        pub slot: usize,
        /// The slot of the plane it ranks.
        pub of_slot: usize,
    }
}
/// A reduction over samples kept in rows and folded into the cell between launches.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cell {
    /// The fold.
    pub op: ReduceOp,
    /// Whether only a later stage reads it and the caller never declared it.
    pub internal: bool,
    /// The components of the cell.
    pub columns: i64,
    /// The row-plane slot of each column in this unit, absent when the unit binds none.
    pub slots: Option<Vec<usize>>,
    /// The slot of each column's compensation of a sum, or of the samples that won the rows of a minimum or maximum, absent when
    /// the cell has none.
    pub comp_slots: Option<Vec<usize>>,
    /// Whether the cell takes the sample of the winner of its rows, not their value (a minimum or maximum with `comp_slots`).
    pub position: bool,
    /// The cell's name.
    pub name: String,
}
impl Wire for Cell {
    // written by hand: `position` is written only when set, so the record of a cell that has none is what it always was
    fn put(&self) -> Json {
        let mut members = vec![
            ("op".to_string(), self.op.put()),
            ("internal".to_string(), self.internal.put()),
            ("columns".to_string(), self.columns.put()),
            ("slots".to_string(), self.slots.put()),
            ("comp_slots".to_string(), self.comp_slots.put()),
        ];
        if self.position {
            members.push(("position".to_string(), Json::Bool(true)));
        }
        members.push(("name".to_string(), self.name.put()));
        Json::Obj(members)
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        let mut keys = Keys::of(present(json, key)?, "Cell")?;
        let found = Cell {
            op: <ReduceOp as Wire>::get(keys.opt("op"), "op")?,
            internal: <bool as Wire>::get(keys.opt("internal"), "internal")?,
            columns: <i64 as Wire>::get(keys.opt("columns"), "columns")?,
            slots: <Option<Vec<usize>> as Wire>::get(keys.opt("slots"), "slots")?,
            comp_slots: <Option<Vec<usize>> as Wire>::get(keys.opt("comp_slots"), "comp_slots")?,
            position: keys.opt("position").map_or(Ok(false), |flag| {
                <bool as Wire>::get(Some(flag), "position")
            })?,
            name: <String as Wire>::get(keys.opt("name"), "name")?,
        };
        keys.done()?;
        Ok(found)
    }
}
record! {
    /// A plane keyed by kept sample axes, owned by the runtime between stages.
    pub struct Keyed {
        /// The entries of one key's payload.
        pub width: i64,
        /// One label per kept axis, absent when unlabelled; the axis count is its length.
        pub axis_labels: Vec<Option<String>>,
        /// One extent per kept axis, -1 for a runtime axis.
        pub axis_extents: Vec<i64>,
        /// The extents of one key's payload.
        pub payload: Vec<i64>,
        /// The plane's name.
        pub name: String,
    }
}
record! {
    /// A scratch plane the runtime makes once per kernel and sample count.
    pub struct TeamPlane {
        /// The element type.
        pub dtype: WireDtype,
        /// What a slice stands for.
        pub unit: PlaneUnit,
        /// The plane's own shape.
        pub layout: PlaneLayout,
        /// Wide placement: the unit count and whether the plane is filled.
        pub wide: WideLayout,
        /// With unit key: the index in the body's keyed table.
        pub keyed: Option<usize>,
        /// With unit target: the slot whose cells the slices stand for.
        pub target_slot: Option<usize>,
        /// The elements of one slice (a slice per sample, key, target or launch, as `unit` states).
        pub size: i64,
        /// The value at the start of every run, read only when `fill_promised`.
        pub fill: i64,
        /// The plane's name.
        pub name: String,
        /// With unit target: the index in the kernel's stages of the unit whose body holds `target_slot`; none: this unit.
        pub target_stage: Option<usize>,
        /// Whether `fill` is promised at the start of every run.
        pub fill_promised: bool,
    }
}
record! {
    /// One branch's operation counts per sample, as the cost model counts them. The header's vectorisation bits are not here: their
    /// verdict comes from the host loop's own writer, so the record leaves them unstated until that writer states them.
    pub struct BranchCost {
        /// Arithmetic operations at 32 bits.
        pub arith32: f64,
        /// Arithmetic operations at 64 bits.
        pub arith64: f64,
        /// Special functions at 32 bits.
        pub special32: f64,
        /// Special functions at 64 bits.
        pub special64: f64,
        /// Plane reads at the sample index.
        pub loads: f64,
        /// Reads at a computed index.
        pub gathers: f64,
        /// The longest dependent arithmetic chain at 32 bits.
        pub chain32: f64,
        /// The longest dependent arithmetic chain at 64 bits.
        pub chain64: f64,
        /// The special functions on the 32-bit chain.
        pub chain_special32: f64,
        /// The special functions on the 64-bit chain.
        pub chain_special64: f64,
        /// The plane writes; none when no sink takes the group's value directly.
        pub stores: Option<f64>,
        /// Whether the counts are not the branch's price: it holds a loop with a run-time bound and no maximum, which the counts leave
        /// out.
        pub unpriced: bool,
    }
}
record! {
    /// One dispatch group of a unit.
    pub struct Dispatch {
        /// The strategy.
        pub strategy: DispatchStrategy,
        /// The branch-mix counters of an auto group.
        pub mix_slot: Option<usize>,
        /// The per-sample class plane of a segmented group.
        pub class_slot: Option<usize>,
        /// The stale mask of a segmented group with a dynamic selector.
        pub stale_slot: Option<usize>,
        /// The run offsets of a segmented group.
        pub offsets_slot: Option<usize>,
        /// The classify unit of a segmented group with a static selector.
        pub classify: Option<UnitRef>,
        /// The group's name.
        pub name: String,
        /// The group's number of branches: the dispatch's, read from the kernel's IR.
        pub k: usize,
        /// The branch units of a segmented group in selector-value order, the unit of branch `j` running over the run of class `j`.
        pub branches: Vec<UnitRef>,
        /// The fused unit of a segmented group with a dynamic selector, run over the index set of the stale samples.
        pub sweep: Option<UnitRef>,
        /// The cost of each branch of an auto group, in branch order; empty for any other group.
        pub branch_costs: Vec<BranchCost>,
        /// Whether no sink of the kernel writes a plane the selector reads.
        pub static_selector: bool,
        /// The `[role, name]` slots the selector reads in the kernel's walk, sorted.
        pub selector_reads: Vec<Vec<String>>,
    }
}
record! {
    /// The typed walk of a unit: its slots and the planes the runtime makes for it.
    pub struct Body {
        /// How loads and stores relate samples.
        pub access: Access,
        /// The samples per row of a cell, 0 without cells.
        pub cell_row: i64,
        /// The most chunks of an ordered scatter, 0 for none.
        pub scatter_chunks: i64,
        /// The argument slots in order.
        pub slots: Vec<Slot>,
        /// The compensation planes.
        pub companions: Vec<Companion>,
        /// The counts of appended planes.
        pub counts: Vec<Counted>,
        /// The planes of winner samples.
        pub winners: Vec<Ranked>,
        /// The cells.
        pub cells: Vec<Cell>,
        /// The keyed planes.
        pub keyed: Vec<Keyed>,
        /// The scratch planes.
        pub team_planes: Vec<TeamPlane>,
        /// The dispatch groups.
        pub dispatches: Vec<Dispatch>,
    }
}
record! {
    /// The named axes of a sink.
    pub struct PlaneAxes {
        /// The sink's slot.
        pub slot: usize,
        /// One label per axis.
        pub labels: Vec<Option<String>>,
        /// One extent per axis, -1 for a runtime one.
        pub extents: Vec<i64>,
        /// One slot per axis: the slot that carries a runtime axis's extent, -1 for a static axis.
        pub extent_slots: Vec<i64>,
    }
}
record! {
    /// A thread box: each thread serves `t` samples `stride` apart.
    pub struct ThreadBox {
        /// The sample axis.
        pub axis: i64,
        /// The samples per thread.
        pub t: i64,
        /// The distance between a thread's samples.
        pub stride: i64,
    }
}
record! {
    /// The launch shape of a unit.
    pub struct Launch {
        /// The device threads per block a launch must use, 0 for the runtime's choice.
        pub block: i64,
        /// The active set's map slot.
        pub active_map_slot: Option<usize>,
        /// The active set's live-sample count slot.
        pub active_count_slot: Option<usize>,
        /// The caller's index-set map slot.
        pub index_map_slot: Option<usize>,
        /// The caller's prefix count slot.
        pub index_count_slot: Option<usize>,
        /// The lanes per compaction group.
        pub group: i64,
        /// One label per axis of the sample space; the axis count is its length.
        pub sample_labels: Vec<Option<String>>,
        /// One extent per axis of the sample space, -1 for a runtime one.
        pub sample_extents: Vec<i64>,
        /// The named axes of the sinks.
        pub plane_axes: Vec<PlaneAxes>,
    }
}
record! {
    /// The measured rows of the steps-reverse choice.
    pub struct StepsTable {
        /// The batch the rows are measured in.
        pub regime: StepsRegime,
        /// The state width of each row; the row count is its length.
        pub widths: Vec<i64>,
        /// The step count of each row.
        pub ks: Vec<i64>,
        /// The narrowest regime of each row.
        pub lo: Vec<f64>,
        /// The widest regime of each row.
        pub hi: Vec<f64>,
    }
}
record! {
    /// How a finishing unit stops a sample and steps.
    pub struct Finish {
        /// The flag bits.
        pub flags: u32,
        /// The slot of the mask it marks.
        pub mask_slot: usize,
        /// The slot of the counter of newly finished samples.
        pub counter_slot: usize,
        /// The slot of the steps word of an auto count.
        pub steps_slot: Option<usize>,
        /// The steps one launch takes, -1 for auto, never 0.
        pub steps: i64,
        /// The most steps of an auto launch, none for a fixed count (the C record writes 0).
        pub steps_max: Option<i64>,
        /// One step's operation count, -1 for not counted.
        pub step_ops: Option<i64>,
        /// One step's 64-bit float operations in the IR, -1 for not counted.
        pub fp64_ops_ir: Option<i64>,
        /// The comparisons of the stop rule, counted from the kernel's IR: 0 when it has none.
        pub n_events: i64,
    }
}
record! {
    /// The team a stage runs on; indices are into the body of the unit that lists the stage.
    pub struct Team {
        /// What a block stands for.
        pub grid: TeamGrid,
        /// The threads of one team.
        pub threads: i64,
        /// The warps of one team of a warp per lane.
        pub warps: i64,
        /// The lanes one block serves.
        pub lanes: i64,
        /// The blocks per key.
        pub groups: i64,
        /// With grid keys: the index in the keyed table.
        pub keyed: Option<usize>,
        /// With grid chunks or targets: the slot the scatter adds into.
        pub of_slot: Option<usize>,
        /// With grid chunks: the index in the team planes of the out-of-range flags.
        pub status_plane: Option<usize>,
        /// With grid chunks or targets: the index in the kernel's stages of the unit whose body holds `of_slot`; none: the source.
        pub of_stage: Option<usize>,
    }
}
record! {
    /// A scratch entry of a group: memory local to one group, its values and their count and bytes per group.
    pub struct GroupScratch {
        /// Whose memory it is: an authored scratch plane or the work array of a reduce or scan.
        pub kind: ScratchKind,
        /// The type of one scalar of a value.
        pub dtype: WireDtype,
        /// The extents of one value, empty for a scalar.
        pub shape: Vec<i64>,
        /// Scalars per group: the size bound of the group times the product of `shape`.
        pub elements: i64,
        /// Bytes per group: `elements` times the width of `dtype`.
        pub bytes: i64,
        /// The declared name.
        pub name: String,
        /// The slot the runtime makes for the entry where a target holds it in a plane; every lowered entry states one.
        pub slot: Option<usize>,
    }
}
record! {
    /// The group of a unit: what a group is and what one costs, not how it is served.
    pub struct Group {
        /// Which lanes make up one group.
        pub membership: GroupMembership,
        /// The phases of the body, at least 1.
        pub phases: i64,
        /// A key group: the slot of the per-sample key.
        pub key_slot: Option<usize>,
        /// A count group: the lanes of a group.
        pub count: Option<i64>,
        /// The size bound of a group in lanes; absent when the bound is known only at run time or is not stated.
        pub max_size: Option<i64>,
        /// A key group: the bound of the keys, every key of a sample lies in `[0, key_bound)`; 0 for any other membership.
        pub key_bound: i64,
        /// A key group: the slot of the plane the runtime makes for the order of the samples by key.
        pub order_slot: Option<usize>,
        /// A key group: the slot of the plane the runtime makes for the first place of each key's run in that order.
        pub starts_slot: Option<usize>,
        /// The bytes of all scratch entries of one group, local and held by the runtime alike.
        pub scratch_bytes: i64,
        /// An axes group: the indices of the launch's sample axes that span a group.
        pub axes: Vec<usize>,
        /// The scratch entries: the authored planes in declaration order, then the work arrays in node order.
        pub scratch: Vec<GroupScratch>,
        /// The slots of the planes the unit assumes are distinct memory (those the host text reads or writes through restrict
        /// pointers), in slot order.
        pub distinct_slots: Vec<usize>,
    }
}
record! {
    /// One stage of a split unit.
    pub struct Stage {
        /// The stage unit.
        pub unit: UnitRef,
        /// The cells it reads.
        pub cells_in: Vec<String>,
        /// The cells it stores.
        pub cells_out: Vec<String>,
        /// What it ranges over.
        pub space: StageSpace,
        /// With space keys: the index in the keyed table of the plane whose keys it ranges over.
        pub keyed: Option<usize>,
        /// The team it runs on.
        pub team: Option<Team>,
    }
}
closed! {
    /// What a derived unit is to a runner.
    pub enum DerivedRole {
        /** The one-step taping twin. */ Tape = 0 => "EG_DERIVED_TAPE",
        /** The K-step taping twin. */ TapeFused = 1 => "EG_DERIVED_TAPE_FUSED",
        /** The per-step reverse unit. */ StepVjp = 2 => "EG_DERIVED_STEP_VJP",
        /** The K-step reverse unit. */ FusedVjp = 3 => "EG_DERIVED_FUSED_VJP",
        /** The event refine entry. */ RefineEntry = 4 => "EG_DERIVED_REFINE_ENTRY",
        /** The refine entry with its derivative in the event time. */ RefineNewton = 5 => "EG_DERIVED_REFINE_NEWTON",
        /** The reverse unit of the refine entry. */ RefineVjp = 6 => "EG_DERIVED_REFINE_VJP",
        /** The state guard. */ StateGuard = 7 => "EG_DERIVED_STATE_GUARD",
        /** The reverse unit of the state guard. */ StateGuardVjp = 8 => "EG_DERIVED_STATE_GUARD_VJP",
    }
}
closed! {
    /// What quantity a link of a derived unit refers to.
    pub enum LinkWhat {
        /** The primal's slot. */ PrimalSlot = 0 => "EG_WHAT_PRIMAL_SLOT",
        /** The start copy of the primal's time plane. */ Time0 = 1 => "EG_WHAT_TIME0",
        /** A step plane. */ Steps = 2 => "EG_WHAT_STEPS",
        /** The candidate or located time inside the stop step. */ Tau = 3 => "EG_WHAT_TAU",
        /** The length of the accepted step. */ TimeStep = 4 => "EG_WHAT_TIME_STEP",
        /** An event guard, zero at the crossing. */ Guard = 5 => "EG_WHAT_GUARD",
        /** The tape rows of a primal state. */ TapeRow = 6 => "EG_WHAT_TAPE_ROW",
        /** A primal state at the candidate time. */ Refined = 7 => "EG_WHAT_REFINED",
    }
}
closed! {
    /// In which form a derived unit holds what a link refers to.
    pub enum LinkForm {
        /** The quantity itself. */ Value = 0 => "EG_FORM_VALUE",
        /** Its derivative in the candidate time. */ Dot = 1 => "EG_FORM_DOT",
        /** The cotangent arriving at it. */ AdjointIn = 2 => "EG_FORM_ADJOINT_IN",
        /** The unit's output cotangent of it. */ AdjointOut = 3 => "EG_FORM_ADJOINT_OUT",
        /** An accumulated gradient. */ Grad = 4 => "EG_FORM_GRAD",
        /** A plane filled with ones. */ Seed = 5 => "EG_FORM_SEED",
        /** Written by the unit, read by nobody. */ Discard = 6 => "EG_FORM_DISCARD",
        /** The plane as the launch that writes it left it. */ Finished = 7 => "EG_FORM_FINISHED",
    }
}
record! {
    /// One taped plane: rows `row0` to `row0 + rows` of the tape hold the primal's slot `slot`.
    pub struct Taped {
        /// The slot in the primal.
        pub slot: usize,
        /// The first row.
        pub row0: i64,
        /// The rows.
        pub rows: i64,
    }
}
record! {
    /// One slot of a derived unit: what it refers to and in which form.
    pub struct Link {
        /// The slot in this unit.
        pub slot: usize,
        /// What it refers to.
        pub what: LinkWhat,
        /// The slot it is of, absent for none.
        pub of_slot: Option<usize>,
        /// Whether a gradient is summed over samples.
        pub reduced: bool,
        /// The form the unit holds it in.
        pub form: LinkForm,
    }
}
/// The flag bits of a matrix product, with the header's macro names.
pub const GEMM_FLAGS: [(u32, &str); 4] = [
    (1 << 0, "EG_GEMM_TRANS_A"),
    (1 << 1, "EG_GEMM_TRANS_B"),
    (1 << 2, "EG_GEMM_TRANS_C"),
    (1 << 3, "EG_GEMM_ACCUMULATE"),
];
/// The flag of a product whose A is stored (k, m).
pub const GEMM_TRANS_A: u32 = 1 << 0;
/// The flag of a product whose B is stored (n, k).
pub const GEMM_TRANS_B: u32 = 1 << 1;
/// The flag of a product whose C is stored through a transposed view.
pub const GEMM_TRANS_C: u32 = 1 << 2;
/// The flag of a product that adds into C.
pub const GEMM_ACCUMULATE: u32 = 1 << 3;
/// An extent that is the run's sample count over the record's `sample_fanin`.
pub const GEMM_PER_SAMPLE: i64 = -1;
record! {
    /// One matrix product of a gemm unit over three of its slots, as stored shapes.
    pub struct GemmCall {
        /// The flag bits (`GEMM_FLAGS`).
        pub flags: u32,
        /// The slot that is A.
        pub a_slot: usize,
        /// The slot that is B.
        pub b_slot: usize,
        /// The slot that is C, a written one.
        pub c_slot: usize,
        /// The stored rows of A.
        pub a_rows: i64,
        /// The stored columns of A.
        pub a_cols: i64,
        /// The stored rows of B.
        pub b_rows: i64,
        /// The stored columns of B.
        pub b_cols: i64,
        /// The stored rows of C.
        pub c_rows: i64,
        /// The stored columns of C.
        pub c_cols: i64,
    }
}
record! {
    /// The matrix products a unit that is one dense contraction is, stated beside its kernel, which it still carries in full: a
    /// host plan runs the kernel's own loop and a device plan the products.
    pub struct Gemm {
        /// The other operand's free extent: a `GEMM_PER_SAMPLE` extent is the run's sample count over it; 0: none.
        pub sample_fanin: i64,
        /// The products, run in order.
        pub calls: Vec<GemmCall>,
    }
}
record! {
    /// A dense contraction a unit is: the products it states and the way the library's card runs it, stated whatever the route.
    pub struct Contraction {
        /// The route word: `gemm` (matrix products beside the kernel) or `direct` (the kernel's own loop).
        pub route: String,
        /// The products, over the unit's slots.
        pub products: Gemm,
    }
}
record! {
    /// What a derived unit is to its primal.
    pub struct Derived {
        /// The unit's role.
        pub role: DerivedRole,
        /// The primal's index in the library's table.
        pub of_unit: usize,
        /// The tape slot of a taping twin.
        pub tape_slot: Option<usize>,
        /// The rows of one recorded step.
        pub tape_rows: i64,
        /// The applied steps slot.
        pub steps_slot: Option<usize>,
        /// The slot that switches taping.
        pub tape_on_slot: Option<usize>,
        /// The time plane's start copy.
        pub time0_slot: Option<usize>,
        /// The word of steps a fused unit runs.
        pub fused_steps_slot: Option<usize>,
        /// The taped planes.
        pub taped: Vec<Taped>,
        /// The slots' links.
        pub links: Vec<Link>,
    }
}
/// The value of a fact a target's library states of a unit: a text or a whole number.
#[derive(Debug, Clone, PartialEq)]
pub enum FactValue {
    /// A name or a word.
    Text(String),
    /// A whole number.
    Number(i64),
}

impl Default for FactValue {
    fn default() -> Self {
        FactValue::Number(0)
    }
}

impl Wire for FactValue {
    fn put(&self) -> Json {
        match self {
            FactValue::Text(text) => Json::Str(text.clone()),
            FactValue::Number(number) => Json::Num(number.to_string()),
        }
    }
    fn get(json: Option<&Json>, key: &str) -> Result<Self, Refusal> {
        match present(json, key)? {
            Json::Str(text) => Ok(FactValue::Text(text.clone())),
            Json::Num(_) => i64::get(json, key).map(FactValue::Number),
            _ => Err(wrong(key, "neither a text nor a whole number")),
        }
    }
}

record! {
    /// One fact a target's library states of a unit, by name.
    pub struct TargetFact {
        /// The fact's name.
        pub name: String,
        /// Its value.
        pub value: FactValue,
    }
}
record! {
    /// What a unit is to the library of one target when its stage split, its slots or its launch are that library's own: the members
    /// of the unit's meta that the caller does not bind, which a library embeds for its target.
    pub struct TargetPlan {
        /// The flag bits of the unit.
        pub flags: u32,
        /// The digest of the unit's own walk.
        pub digest: String,
        /// How the unit is loaded.
        pub pattern: Pattern,
        /// The stages of the split unit.
        pub stages: Vec<Stage>,
        /// The typed walk, with the slots the target's text binds.
        pub body: Body,
        /// The launch shape.
        pub launch: Launch,
        /// The finish record.
        pub finish: Option<Finish>,
        /// What the unit is to its primal.
        pub derived: Option<Derived>,
        /// The matrix products the unit is.
        pub gemm: Option<Gemm>,
        /// The group of lanes the unit's body runs over.
        pub group: Option<Group>,
    }
}
record! {
    /// What the library of one target states of a unit: the members that differ between targets. A runtime reads its own key's record
    /// only.
    pub struct TargetRecord {
        /// The target's id.
        pub key: String,
        /// The symbol the target's code is called by, when it has one.
        pub entry: Option<String>,
        /// The thread box of the launch, when the unit has one with an axis.
        pub thread_box: Option<ThreadBox>,
        /// The symbol that folds each companion plane of the body, one per companion, in order.
        pub folds: Vec<Option<String>>,
        /// Where the target's text holds each scratch entry of the group, one per entry, in order.
        pub realisations: Vec<ScratchRealisation>,
        /// The target's measured `steps_reverse` rows.
        pub steps_reverse: Option<StepsTable>,
        /// The library's own facts of the unit, sorted by name.
        pub facts: Vec<TargetFact>,
        /// The unit as this target's library lowers it, stated only when it is not the unit's own meta: the stage split or the
        /// slots a library's own form decides.
        pub plan: Option<TargetPlan>,
    }
}
impl TargetRecord {
    /// The text the fact `name` states, none when the record does not state it or states it as a number.
    #[must_use]
    pub fn text(&self, name: &str) -> Option<&str> {
        match self.facts.iter().find(|fact| fact.name == name)?.value {
            FactValue::Text(ref text) => Some(text),
            FactValue::Number(_) => None,
        }
    }

    /// The number the fact `name` states, none when the record does not state it or states it as a text.
    #[must_use]
    pub fn number(&self, name: &str) -> Option<i64> {
        match self.facts.iter().find(|fact| fact.name == name)?.value {
            FactValue::Number(number) => Some(number),
            FactValue::Text(_) => None,
        }
    }
}

record! {
    /// One unit of the library.
    pub struct UnitMeta {
        /// The flag bits of a unit (`UNIT_FLAGS`).
        pub flags: u32,
        /// The unit's name.
        pub name: String,
        /// The digest: 64 hex digits, the 32 bytes of the unit's canonical walk digest.
        pub digest: String,
        /// How the unit is loaded.
        pub pattern: Pattern,
        /// What `Real` is.
        pub precision: Precision,
        /// The bytes of the unit's address type: 4, or 8 when the request states a count of elements that 32 bits do not hold.
        pub address_bytes: i32,
        /// The stages of a split unit.
        pub stages: Vec<Stage>,
        /// The typed walk.
        pub body: Body,
        /// The launch shape.
        pub launch: Launch,
        /// The finish record.
        pub finish: Option<Finish>,
        /// What the unit is to its primal, absent for a primal unit.
        pub derived: Option<Derived>,
        /// The matrix products the unit is, when it is one dense contraction the card routes.
        pub gemm: Option<Gemm>,
        /// The group of lanes the unit's body runs over, when it has one.
        pub group: Option<Group>,
        /// What each target the unit is lowered for states of it, in the plan's library order.
        pub targets: Vec<TargetRecord>,
    }
}
record! {
    /// The fusion row the leading library cut a chain with.
    pub struct PeerFusion {
        /// The registers a kernel uses before any value.
        pub regs_base: i64,
        /// The register file.
        pub regs_file: i64,
        /// The cost of one more launch, in microseconds.
        pub launch_us: Option<f64>,
        /// The cost of one byte through a plane, in microseconds.
        pub plane_us_per_byte: Option<f64>,
        /// The cost of a byte of local frame over a byte of plane.
        pub local_over_plane: Option<f64>,
    }
}
record! {
    /// The numbers the steps of the lowering decided the cut on.
    pub struct PeerNumbers {
        /// The most elements a fold stays unrolled over.
        pub rolled_fold_min: i64,
        /// The widest matrix one thread holds.
        pub linalg_max_dim: i64,
        /// The largest extent a team of threads works on.
        pub linalg_team_max_dim: i64,
        /// The threads of the block of a stage that only copies operands into team scratch.
        pub copy_threads: i64,
        /// The threads of a team for a matrix of order up to `team_threads_large`'s limit.
        pub team_threads: i64,
        /// The threads of a team for a larger matrix.
        pub team_threads_large: i64,
        /// The most chunks of an ordered scatter a launch splits the samples into.
        pub scatter_max_chunks: i64,
        /// The team of each stage of an ordered scatter.
        pub scatter_threads: i64,
        /// The samples one row of a reduction over samples stands for.
        pub cells_row: i64,
    }
}
record! {
    /// What a library that lowers the same build beside the leading one must match: the numbers the cut was decided on, the fusion
    /// row of a chain, whether the leader runs a contraction directly, the build setting keys its target declares and the names of
    /// its units in order (the cut). The caller hands it unread into the other libraries' requests.
    pub struct PeerRecord {
        /// The numbers the steps decided on.
        pub numbers: PeerNumbers,
        /// The fusion row, stated for a chain of kernels.
        pub fusion: Option<PeerFusion>,
        /// Whether a dense contraction is run directly instead of as a matrix product.
        pub direct_contraction: bool,
        /// The build setting keys the leader's target declares: a companion accepts a stated setting its own card does not name
        /// when the leader's target does.
        pub settings: Vec<String>,
        /// The names of the leader's units, in order.
        pub units: Vec<String>,
    }
}
record! {
    /// The `steps_reverse` rows of a build, each stated by the library of its target.
    pub struct StepsPair {
        /// The host's rows.
        pub host: Option<StepsTable>,
        /// The device's rows.
        pub device: Option<StepsTable>,
    }
}
record! {
    /// What a dispatch of a device target costs, as the runtime prices a launch.
    pub struct DispatchCosts {
        /// The cost of one launch, in microseconds.
        pub launch_us: Option<f64>,
        /// The cost of one byte through a plane, in microseconds.
        pub plane_us_per_byte: Option<f64>,
        /// The cost of a byte of local frame over a byte of plane.
        pub local_over_plane: Option<f64>,
    }
}
impl UnitMeta {
    /// The members of the unit that a target's plan may state differently.
    #[must_use]
    pub fn plan(&self) -> TargetPlan {
        TargetPlan {
            flags: self.flags,
            digest: self.digest.clone(),
            pattern: self.pattern,
            stages: self.stages.clone(),
            body: self.body.clone(),
            launch: self.launch.clone(),
            finish: self.finish.clone(),
            derived: self.derived.clone(),
            gemm: self.gemm.clone(),
            group: self.group.clone(),
        }
    }

    /// The unit as the library of the target `key` embeds it: its own plan over the shared members, the unit's own meta when the
    /// target states no plan.
    #[must_use]
    pub fn for_target(&self, key: &str) -> UnitMeta {
        let Some(plan) = self.record(key).and_then(|record| record.plan.clone()) else {
            return self.clone();
        };
        UnitMeta {
            flags: plan.flags,
            digest: plan.digest,
            pattern: plan.pattern,
            stages: plan.stages,
            body: plan.body,
            launch: plan.launch,
            finish: plan.finish,
            derived: plan.derived,
            gemm: plan.gemm,
            group: plan.group,
            ..self.clone()
        }
    }

    /// What the library of the target `key` states of the unit, none when no library of that target lowered it.
    #[must_use]
    pub fn record(&self, key: &str) -> Option<&TargetRecord> {
        self.targets.iter().find(|record| record.key == key)
    }
}

/// The members of the records that are not computed yet, each with the step or writer that knows the value. A member listed here is
/// written as the header's absent value (or past the record's `struct_size`) and never as a value; the next slices shrink the list.
/// Paths: raptor = rs/ir/src, aether = rs/writers/src, lower = components/lowering/src/lower.
pub const NOT_COMPUTED: &[(&str, &str)] = &[
    ("team_plane.wide of a wide OUTPUT plane (`bf`, `y`: a slot the placement made wide, not a scratch plane)", "a design choice: the meta has no member for a wide slot; the recorded launch.wide names it (4 units on k7); the warp step's own planes (`hwd*`) also come from lower/warp.rs `slice`"),
];
