//! Read headerless, tab-separated stripped peptide and protein pairs on stdin and print
//! Pout2Prot's groups: one line per peptide with its group (proteins joined by `;`), the
//! group's subgroups (joined by `,`) and the proteins Occam's razor removed.
//!
//! ```sh
//! printf 'PEPTIDE\tA\nPEPTIDE\tB\nOTHER\tA\n' | pout2prot --occam
//! ```
//!
//! Without `--occam` every protein stays (anti-Occam) and the last field is empty.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    let occam = match std::env::args().nth(1).as_deref() {
        None => false,
        Some("--occam") => true,
        Some(other) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unknown argument {other}: the only one is --occam"),
            ))
        }
    };
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut pairs = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let pair = line.split_once('\t').filter(|(peptide, protein)| {
            !peptide.trim().is_empty()
                && !protein.trim().is_empty()
                && !protein.contains(['\t', ';', ','])
        });
        pairs.push(pair.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "line {} requires one peptide and one protein separated by a tab",
                    i + 1
                ),
            )
        })?);
    }
    let result = mumdia::pout2prot::infer(pairs, occam);
    if result.occam_stopped > 0 {
        eprintln!(
            "the Occam search of {} group(s) stopped at {} combinations; their undecided proteins are all kept",
            result.occam_stopped,
            mumdia::pout2prot::OCCAM_MAX_ATTEMPTS
        );
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    for group in result.groups {
        let proteins = group.proteins.join(";");
        let subgroups: Vec<String> = group.subgroups.iter().map(|s| s.join(";")).collect();
        let (subgroups, removed) = (subgroups.join(","), group.removed.join(";"));
        for peptide in group.peptides {
            writeln!(out, "{peptide}\t{proteins}\t{subgroups}\t{removed}")?;
        }
    }
    out.flush()
}
