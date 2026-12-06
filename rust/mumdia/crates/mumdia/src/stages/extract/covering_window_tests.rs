/// The per-candidate grid used to scan every isolation window. The binary-searched
/// span must select exactly the windows the scan did, for uneven widths and for
/// precursors falling in a gap, or a candidate silently loses part of its scan grid.
#[test]
fn the_searched_span_holds_every_covering_window() {
    // Deliberately uneven: overlapping wide and narrow windows, plus a gap.
    let mut windows: Vec<(f64, f64)> = vec![
        (400.0, 404.0),
        (402.0, 426.0),
        (404.0, 408.0),
        (408.0, 412.0),
        (412.0, 413.0),
        (420.0, 430.0),
        (430.0, 470.0),
        (460.0, 461.0),
    ];
    windows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let max_width = windows
        .iter()
        .map(|w| w.1 - w.0)
        .fold(0.0f64, |a, b| if b > a { b } else { a });
    let mut pms: Vec<f64> = Vec::new();
    for i in 0..2000 {
        pms.push(395.0 + i as f64 * 0.05);
    }
    for &w in &windows {
        pms.push(w.0);
        pms.push(w.1);
    }
    for pm in pms {
        let full: Vec<usize> = (0..windows.len())
            .filter(|&i| windows[i].0 <= pm && pm <= windows[i].1)
            .collect();
        let s = windows.partition_point(|w| w.0 < pm - max_width);
        let e = windows.partition_point(|w| w.0 <= pm);
        let span: Vec<usize> = (s..e)
            .filter(|&i| windows[i].0 <= pm && pm <= windows[i].1)
            .collect();
        assert_eq!(span, full, "pm {pm}");
    }
}
