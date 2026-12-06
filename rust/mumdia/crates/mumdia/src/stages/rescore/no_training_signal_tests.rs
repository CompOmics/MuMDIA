use super::*;

#[test]
fn no_training_signal_is_recognisable_after_travelling_as_anyhow() {
    // The NnTorch arm matches on the type, not on text: a worker message rephrased
    // later must not turn a fallback back into a failed run.
    let e: anyhow::Error = anyhow::Error::new(NoTrainingSignal {
        script: "nn_rescore_worker.py".into(),
    });
    assert!(e.downcast_ref::<NoTrainingSignal>().is_some());
    let msg = e.to_string();
    assert!(
        msg.starts_with("nn_rescore_worker.py found no training signal"),
        "{msg}"
    );
    // The worker's side of the contract.
    let worker = include_str!("../../../../../../../scripts/nn_rescore_worker.py");
    assert!(worker.contains(&format!(
        "NO_TRAINING_SIGNAL_EXIT = {NO_TRAINING_SIGNAL_EXIT}"
    )));
}
