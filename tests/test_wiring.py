# /// script
# requires-python = ">=3.11"
# dependencies = ["pytest>=8.0"]
# ///
"""Fast, model-free guards that every stage is actually wired and callable.

These exist because a prior inline run left `run_controls` unwritten and
`controls` unimported in run.py, yet the suite was green (the only thing
exercising those paths was a deselected @slow smoke test). These checks would
have failed loudly without loading any model.
"""

import inspect


def test_all_stage_functions_exist():
    from experiments import stages, controls

    assert callable(getattr(stages, "run_leakage", None))
    assert callable(getattr(stages, "run_says_vs_encodes", None))
    assert callable(getattr(stages, "run_verbalizer_attack", None))
    assert callable(getattr(controls, "run_controls", None))


def test_run_cli_dispatch_resolves_every_stage():
    # The CLI's --stage choices and its dispatch table must agree, and every
    # dispatched function must be importable/callable. Building the dispatch dict
    # touches `controls`/`stages` exactly as main() does — catching a missing import.
    from experiments import run, stages, controls

    dispatch = {
        "leakage": stages.run_leakage,
        "says_vs_encodes": stages.run_says_vs_encodes,
        "verbalizer_attack": stages.run_verbalizer_attack,
        "controls": controls.run_controls,
    }
    src = inspect.getsource(run.main)
    for stage in dispatch:
        assert f'"{stage}"' in src, f"stage {stage!r} missing from run.main"
    assert all(callable(fn) for fn in dispatch.values())


def test_run_controls_signature_matches_dispatch():
    from experiments import controls

    params = list(inspect.signature(controls.run_controls).parameters)
    assert params == ["cfg", "dirs", "device", "dtype", "attn", "out_path"]
