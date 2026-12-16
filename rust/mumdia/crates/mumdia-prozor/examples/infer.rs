//! Read headerless, tab-separated stripped peptide and protein pairs on stdin.
use std::io::{self, Read, Write};

fn main() -> io::Result<()> {
    if let Some(arg) = std::env::args().nth(1) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("unknown argument {arg}: infer reads tab-separated pairs from stdin and takes no arguments"),
        ));
    }
    let mut input = String::new();
    io::stdin().read_to_string(&mut input)?;
    let mut pairs = Vec::new();
    for (i, line) in input.lines().enumerate() {
        let pair = line.split_once('\t').filter(|(peptide, protein)| {
            !peptide.trim().is_empty()
                && !protein.trim().is_empty()
                && !protein.contains(['\t', ';'])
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
    let mut out = io::BufWriter::new(io::stdout().lock());
    for group in mumdia_prozor::greedy_parsimony(pairs) {
        let winners = group.proteins.join(";");
        let subsumed = group.subsumed_proteins.join(";");
        for peptide in group.peptides {
            writeln!(out, "{peptide}\t{winners}\t{subsumed}")?;
        }
    }
    out.flush()
}
