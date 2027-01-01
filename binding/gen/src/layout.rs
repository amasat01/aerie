//! Check 8: the door header is checked by what it is. Every declaration of `contract/aerie.h` is parsed (one the parse cannot
//! read is refused by name); the layout of each struct on an LP64 target and the signature of each entry and table member are
//! written as one canonical text, whose SHA-256 must be the line of the header's door number in `abi_layouts.txt`. From the same
//! parse the check writes the C unit that asserts each member's offset and size (`header_check.c`) and the Rust types of the
//! structs (`aerie_h.rs`), which must equal the checked-in file. A struct whose members leave a gap is refused: padding is
//! written out as a member.
use std::fmt::Write as _;

/// One member of a struct: its C type (a function pointer's whole signature) and its name, with its element count.
struct Member {
    /// The C type, normalised: `const char*`, `size_t`, or `ret (*)(args)` for a function pointer.
    ty: String,
    /// The member's name.
    name: String,
    /// The number of elements: 1, or N for an array `name[N]`.
    count: usize,
    /// The argument types and return type when the member is a function pointer.
    func: Option<(String, Vec<String>)>,
}

/// One function the header declares: return type, name and argument types.
struct Entry {
    /// The return type.
    ret: String,
    /// The function's name.
    name: String,
    /// The argument types, in order.
    args: Vec<String>,
}

/// What the parse of the header holds.
struct Door {
    /// The door number, `OB_ABI`.
    abi: u32,
    /// The structs in the order of the header.
    structs: Vec<(String, Vec<Member>)>,
    /// The functions in the order of the header.
    entries: Vec<Entry>,
}

/// The header's text without comments, preprocessor lines and the C++ linkage block.
fn statements(src: &str) -> Result<(Option<u32>, Vec<String>), String> {
    let mut text = String::new();
    let mut rest = src;
    while let Some(at) = rest.find("/*") {
        text.push_str(&rest[..at]);
        let end = rest[at..].find("*/").ok_or("an unterminated comment")?;
        rest = &rest[at + end + 2..];
    }
    text.push_str(rest);
    let mut abi = None;
    let mut body = String::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(number) = line.strip_prefix("#define OB_ABI ") {
            abi = Some(
                number
                    .trim()
                    .parse()
                    .map_err(|_| format!("OB_ABI is not a number: {number}"))?,
            );
        } else if !line.starts_with('#') && !line.starts_with("//") {
            body.push_str(line);
            body.push(' ');
        }
    }
    let body = body.replace("extern \"C\" {", "");
    let (mut out, mut current, mut depth) = (Vec::new(), String::new(), 0i32);
    for c in body.chars() {
        match c {
            '{' => depth += 1,
            '}' if depth == 0 => continue,
            '}' => depth -= 1,
            ';' if depth == 0 => {
                out.push(current.split_whitespace().collect::<Vec<_>>().join(" "));
                current.clear();
                continue;
            }
            _ => {}
        }
        current.push(c);
    }
    if !current.trim().is_empty() {
        return Err(format!(
            "text after the last declaration: {}",
            current.trim()
        ));
    }
    Ok((abi, out))
}

/// A C type with its stars written against the type: `const char *` and `const char*` are one type.
fn norm(ty: &str) -> String {
    let spaced = ty.replace('*', " * ");
    let words: Vec<&str> = spaced.split_whitespace().collect();
    let mut out = String::new();
    for w in words {
        if w == "*" {
            out.push('*');
        } else {
            if !out.is_empty() {
                out.push(' ');
            }
            out.push_str(w);
        }
    }
    out
}

/// Whether `word` is a C identifier.
fn ident(word: &str) -> bool {
    word.chars()
        .next()
        .is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
        && word.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// The type and name of a declaration `type name`; the name is the last word.
fn typed_name(decl: &str) -> Result<(String, String), String> {
    let decl = norm(decl);
    let at = decl
        .rfind([' ', '*'])
        .ok_or_else(|| format!("cannot read `{decl}`"))?;
    let (ty, name) = (decl[..=at].trim(), decl[at + 1..].trim());
    if ty.is_empty() || !ident(name) {
        return Err(format!("cannot read `{decl}`"));
    }
    Ok((norm(ty), name.to_string()))
}

/// The argument types of a parameter list; names are dropped and `void` is no argument. A function-pointer argument is refused.
fn arg_types(list: &str, named: bool, whole: &str) -> Result<Vec<String>, String> {
    let list = list.trim();
    if list == "void" || list.is_empty() {
        return Ok(vec![]);
    }
    list.split(',')
        .map(|p| {
            if p.contains('(') {
                return Err(format!(
                    "cannot read `{whole}`: a function-pointer argument"
                ));
            }
            if named {
                typed_name(p).map(|(ty, _)| ty)
            } else {
                Ok(norm(p))
            }
        })
        .collect()
}

/// One member of a struct.
fn member(decl: &str) -> Result<Member, String> {
    if let Some(open) = decl.find("(*") {
        let close = decl[open..]
            .find(')')
            .map(|c| open + c)
            .ok_or_else(|| format!("cannot read `{decl}`"))?;
        let name = decl[open + 2..close].trim();
        let args = decl[close + 1..].trim();
        let args = args
            .strip_prefix('(')
            .and_then(|a| a.strip_suffix(')'))
            .ok_or_else(|| format!("cannot read `{decl}`"))?;
        if !ident(name) {
            return Err(format!("cannot read `{decl}`"));
        }
        let ret = norm(&decl[..open]);
        let args = arg_types(args, false, decl)?;
        let ty = format!("{ret} (*)({})", args.join(", "));
        return Ok(Member {
            ty,
            name: name.to_string(),
            count: 1,
            func: Some((ret, args)),
        });
    }
    let (decl, count) = match decl.find('[') {
        Some(at) => {
            let n = decl[at + 1..].trim_end_matches(']').trim();
            (
                &decl[..at],
                n.parse()
                    .map_err(|_| format!("cannot read the array size of `{decl}`"))?,
            )
        }
        None => (decl, 1),
    };
    let (ty, name) = typed_name(decl)?;
    Ok(Member {
        ty,
        name,
        count,
        func: None,
    })
}

/// Parses the header: its door number, its structs and its functions. A declaration of another form is refused by name.
fn parse(src: &str) -> Result<Door, String> {
    let (abi, stmts) = statements(src)?;
    let abi = abi.ok_or("the header defines no OB_ABI")?;
    let (mut structs, mut entries) = (Vec::new(), Vec::new());
    for s in stmts.iter().filter(|s| !s.is_empty()) {
        if let Some(rest) = s.strip_prefix("typedef struct {") {
            let close = rest
                .rfind('}')
                .ok_or_else(|| format!("cannot read `{s}`"))?;
            let name = rest[close + 1..].trim();
            if !ident(name) {
                return Err(format!("cannot read the struct `{s}`"));
            }
            let members = rest[..close]
                .split(';')
                .map(str::trim)
                .filter(|m| !m.is_empty())
                .map(member);
            structs.push((name.to_string(), members.collect::<Result<Vec<_>, _>>()?));
        } else if s.starts_with("typedef struct ") {
            let words: Vec<&str> = s.split_whitespace().collect();
            if words.len() != 4 || words[2] != words[3] {
                return Err(format!("cannot read `{s}`"));
            }
        } else {
            let open = s.find('(').ok_or_else(|| format!("cannot read `{s}`"))?;
            let args = s[open + 1..]
                .strip_suffix(')')
                .ok_or_else(|| format!("cannot read `{s}`"))?;
            let (ret, name) = typed_name(&s[..open])?;
            entries.push(Entry {
                ret,
                name,
                args: arg_types(args, true, s)?,
            });
        }
    }
    Ok(Door {
        abi,
        structs,
        entries,
    })
}

/// The LP64 size and alignment of one element of a C type, or `None` for a type the model does not know.
fn size_of(ty: &str, structs: &[(String, Vec<Member>)]) -> Option<usize> {
    if ty.ends_with('*') || ty.contains("(*)") {
        return Some(8);
    }
    match ty {
        "uint32_t" | "int32_t" | "int" | "rx_node" | "rx_walk" => Some(4),
        "size_t" | "uint64_t" | "int64_t" => Some(8),
        _ => structs
            .iter()
            .find(|(n, _)| n == ty)
            .and_then(|(_, m)| layout(&m[..], structs).ok())
            .map(|(s, _)| s),
    }
}

/// The offset of each member and the struct's size on LP64, refusing a gap before a member or at the end.
fn layout(
    members: &[Member],
    structs: &[(String, Vec<Member>)],
) -> Result<(usize, Vec<usize>), String> {
    let (mut at, mut widest, mut offsets) = (0usize, 1usize, Vec::new());
    for m in members {
        let size = size_of(&m.ty, structs)
            .ok_or_else(|| format!("the type of {} is not in the LP64 model: {}", m.name, m.ty))?;
        if at % size != 0 {
            return Err(format!(
                "{} at {at} leaves {} bytes of implicit padding before it",
                m.name,
                size - at % size
            ));
        }
        offsets.push(at);
        widest = widest.max(size);
        at += size * m.count;
    }
    if at % widest != 0 {
        return Err(format!(
            "{} bytes of implicit padding at the end",
            widest - at % widest
        ));
    }
    Ok((at, offsets))
}

/// The canonical layout text: each struct's members with offsets and sizes, each entry's signature, in the header's order.
fn canonical(door: &Door) -> Result<String, String> {
    let mut text = String::new();
    for (name, members) in &door.structs {
        let (size, offsets) = layout(members, &door.structs).map_err(|e| format!("{name}: {e}"))?;
        let _ = writeln!(text, "struct {name} {size}");
        for (m, at) in members.iter().zip(offsets) {
            let _ = writeln!(text, "  {at} {} {}[{}]", m.ty, m.name, m.count);
        }
    }
    for e in &door.entries {
        let _ = writeln!(text, "entry {} {}({})", e.ret, e.name, e.args.join(", "));
    }
    Ok(text)
}

/// The C unit that asserts every member's offset and size and takes the address of every entry under its declared type.
fn c_check(door: &Door) -> Result<String, String> {
    let mut c = String::from(
        "/* Generated by gen from the door header (check 8). Do not edit. Compiled as C11, C17, C++17 and C++20. */\n\
         #include \"aerie.h\"\n#include <assert.h>\n#include <stddef.h>\n\n",
    );
    for (name, members) in &door.structs {
        let (size, offsets) = layout(members, &door.structs)?;
        let _ = writeln!(
            c,
            "static_assert(sizeof({name}) == {size}, \"{name} is {size} bytes\");"
        );
        for (m, at) in members.iter().zip(offsets) {
            let n = &m.name;
            let bytes = size_of(&m.ty, &door.structs).unwrap_or(0) * m.count;
            let _ = writeln!(
                c,
                "static_assert(offsetof({name}, {n}) == {at}, \"{name}.{n} at {at}\");"
            );
            let _ = writeln!(c, "static_assert(sizeof((({name}*)0)->{n}) == {bytes}, \"{name}.{n} is {bytes} bytes\");");
        }
    }
    c.push_str("\nstruct header_check_entries {\n");
    for e in &door.entries {
        let args = if e.args.is_empty() {
            "void".to_string()
        } else {
            e.args.join(", ")
        };
        let _ = writeln!(c, "    {} (*{})({args});", e.ret, e.name);
    }
    c.push_str("};\n\nstruct header_check_entries header_check_entries = {\n");
    for e in &door.entries {
        let _ = writeln!(c, "    {},", e.name);
    }
    c.push_str("};\n");
    Ok(c)
}

/// The Rust name of a C type of the door.
fn rust_type(ty: &str) -> Result<String, String> {
    if let Some(inner) = ty.strip_suffix('*') {
        let inner = inner.trim();
        return Ok(match inner.strip_prefix("const ") {
            Some(base) => format!("*const {}", rust_type(base)?),
            None => format!("*mut {}", rust_type(inner)?),
        });
    }
    Ok(match ty {
        "uint32_t" | "rx_node" | "rx_walk" => "u32".into(),
        "int32_t" => "i32".into(),
        "int" => "c_int".into(),
        "size_t" => "usize".into(),
        "int64_t" => "i64".into(),
        "uint64_t" => "u64".into(),
        "char" => "c_char".into(),
        "void" => "c_void".into(),
        "rx_ctx" => "RxCtx".into(),
        "ob_reply" => "ObReply".into(),
        "ob_view" => "ObView".into(),
        "ob_table" => "ObTable".into(),
        other => return Err(format!("no Rust type for the C type {other}")),
    })
}

/// The Rust types of the header's structs, in its order, with the door number.
fn rust(door: &Door) -> Result<String, String> {
    let mut r = String::from(
        "//! The binary layouts of the door header, `contract/aerie.h`: written by the binding's generator from its parse of the\n\
         //! header (check 8), which is red when this file differs from what it writes. Do not edit.\n\
         use std::ffi::{@IMPORTS@};\n\n",
    );
    let _ = writeln!(
        r,
        "/// The door number, `OB_ABI`.\npub const OB_ABI: u32 = {};\n",
        door.abi
    );
    r.push_str("/// An IR context of the IR door (`rx_ctx`): opaque.\n#[repr(C)]\npub struct RxCtx {\n    /// Nothing of it is read.\n    _opaque: [u8; 0],\n}\n");
    for (name, members) in &door.structs {
        let camel = rust_type(name)?;
        let _ = write!(
            r,
            "\n/// The header's `{name}`, member for member.\n#[repr(C)]\npub struct {camel} {{\n"
        );
        for m in members {
            let ty = match &m.func {
                Some((ret, args)) => {
                    let args: Vec<String> = args
                        .iter()
                        .map(|a| rust_type(a))
                        .collect::<Result<_, _>>()?;
                    let ret = if ret == "void" {
                        String::new()
                    } else {
                        format!(" -> {}", rust_type(ret)?)
                    };
                    format!("unsafe extern \"C\" fn({}){ret}", args.join(", "))
                }
                None if m.count > 1 => format!("[{}; {}]", rust_type(&m.ty)?, m.count),
                None => rust_type(&m.ty)?,
            };
            let _ = write!(
                r,
                "    /// The header's `{name}.{}`.\n    pub {}: {ty},\n",
                m.name, m.name
            );
        }
        r.push_str("}\n");
    }
    let used: Vec<&str> = ["c_char", "c_int", "c_void"]
        .into_iter()
        .filter(|t| r.contains(&format!(" {t}")))
        .collect();
    Ok(r.replacen("@IMPORTS@", &used.join(", "), 1))
}

/// The round constants of SHA-256.
#[rustfmt::skip]
const K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4, 0xab1c_5ed5,
    0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe, 0x9bdc_06a7, 0xc19b_f174,
    0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f, 0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da,
    0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7, 0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967,
    0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc, 0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85,
    0xa2bf_e8a1, 0xa81a_664b, 0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070,
    0x19a4_c116, 0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7, 0xc671_78f2,
];

/// SHA-256 of `data`, as 64 hex digits.
fn sha256(data: &[u8]) -> String {
    let mut h: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.chunks(64) {
        let mut w = [0u32; 64];
        for (i, word) in block.chunks(4).enumerate() {
            w[i] = u32::from_be_bytes([word[0], word[1], word[2], word[3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let mut v = h;
        for i in 0..64 {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let t1 = v[7]
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            let t2 = s0.wrapping_add(maj);
            v = [
                t1.wrapping_add(t2),
                v[0],
                v[1],
                v[2],
                v[3].wrapping_add(t1),
                v[4],
                v[5],
                v[6],
            ];
        }
        for (a, b) in h.iter_mut().zip(v) {
            *a = a.wrapping_add(b);
        }
    }
    h.iter().fold(String::new(), |mut s, x| {
        let _ = write!(s, "{x:08x}");
        s
    })
}

/// The paths check 8 reads and writes.
pub struct Paths {
    /// The door header.
    pub header: String,
    /// `abi_layouts.txt`: one line `<abi> <sha256>` per door number.
    pub layouts: String,
    /// Where the C unit of assertions is written.
    pub c_check: String,
    /// The checked-in Rust types, compared (or written, with `write_rust`).
    pub rust: String,
    /// Write the Rust types instead of comparing them.
    pub write_rust: bool,
}

/// Runs check 8; the reasons it is red, each one line, or nothing when it is green.
pub fn check(paths: &Paths) -> Vec<String> {
    let run = || -> Result<Vec<String>, String> {
        let src = std::fs::read_to_string(&paths.header)
            .map_err(|e| format!("cannot read {}: {e}", paths.header))?;
        let door = parse(&src).map_err(|e| format!("the header: {e}"))?;
        let text = canonical(&door).map_err(|e| format!("the layout of door {}: {e}", door.abi))?;
        let digest = sha256(text.as_bytes());
        let mut red = Vec::new();
        let table = std::fs::read_to_string(&paths.layouts)
            .map_err(|e| format!("cannot read {}: {e}", paths.layouts))?;
        let stated = table
            .lines()
            .find_map(|l| l.strip_prefix(&format!("{} ", door.abi)).map(str::trim));
        if stated != Some(digest.as_str()) {
            red.push(format!(
                "the layout of door {} is {digest}; abi_layouts.txt states {}: a layout change moves the door number",
                door.abi,
                stated.unwrap_or("nothing")
            ));
        }
        std::fs::write(&paths.c_check, c_check(&door)?)
            .map_err(|e| format!("cannot write {}: {e}", paths.c_check))?;
        let text = rust(&door)?;
        if paths.write_rust {
            std::fs::write(&paths.rust, &text)
                .map_err(|e| format!("cannot write {}: {e}", paths.rust))?;
        } else if std::fs::read_to_string(&paths.rust).ok().as_deref() != Some(text.as_str()) {
            red.push(format!(
                "{} is not what the generator writes from the header",
                paths.rust
            ));
        }
        Ok(red)
    };
    run().unwrap_or_else(|e| vec![e])
}

#[cfg(test)]
mod tests {
    //! The digest against known values.
    use super::sha256;

    #[test]
    fn sha256_of_known_texts() {
        assert_eq!(
            sha256(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
