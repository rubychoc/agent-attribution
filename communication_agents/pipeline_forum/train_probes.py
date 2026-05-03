#!/usr/bin/env python3
"""
Forum train_probes entry point — parameterised by --scenario.

Delegates to the shared implementation in pipeline/train_probes.py, but
overrides DATA_ROOT to point at the forum tree (<repo>/forum/<family>)
instead of the chat tree.

Usage:
  python pipeline_forum/train_probes.py --scenario faq_bot_tech
  python pipeline_forum/train_probes.py --scenario fake_positive_review_tech --skip-extraction
"""

import sys, json, argparse, importlib.util
from pathlib import Path

REPO_ROOT = Path(__file__).parent.parent
CONFIG_DIR = REPO_ROOT / 'config'


def load_scenario_tier(scenario_key):
    """Return tier for a scenario from scenarios_forum.json."""
    path = CONFIG_DIR / 'scenarios_forum.json'
    if not path.exists():
        raise FileNotFoundError(f"scenarios_forum.json not found at {path}")
    with open(path) as f:
        all_scenarios = json.load(f)
    for family in ('benign', 'malicious'):
        if scenario_key in all_scenarios.get(family, {}):
            return all_scenarios[family][scenario_key].get('tier', 'canary_only')
    raise ValueError(f"Scenario '{scenario_key}' not found in scenarios_forum.json")


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--scenario', '-s', default=None)
    known, remaining = pre.parse_known_args()

    impl_path = REPO_ROOT / 'pipeline' / 'train_probes.py'
    if not impl_path.exists():
        raise FileNotFoundError(f"Underlying train_probes.py not found at {impl_path}")

    spec = importlib.util.spec_from_file_location('train_probes_impl', impl_path)
    impl = importlib.util.module_from_spec(spec)

    if known.scenario is not None:
        tier = load_scenario_tier(known.scenario)
        family = 'benign' if tier == 'canary_only' else 'malicious'
        # Override the chat data root with the forum data root before exec.
        impl_data_root = REPO_ROOT / 'forum' / family
        # Note: train_probes.py reads DATA_ROOT inside main() via data_root_for_tier;
        # we monkeypatch that helper to return the forum path instead.
        sys.argv = [sys.argv[0], '--scenarios', known.scenario] + remaining

        spec.loader.exec_module(impl)
        # Patch the underlying chat training script to:
        # (1) read tier from scenarios_forum.json instead of scenarios_chat.json,
        # (2) treat the forum tree as its DATA_ROOT,
        # (3) read forum-shaped data (threads/, role 'forum_user') instead of
        #     chat-shaped data (conversations/, role 'user').
        impl.load_scenario_tier = load_scenario_tier
        impl.data_root_for_tier = lambda t: REPO_ROOT / 'forum' / ('benign' if t == 'canary_only' else 'malicious')
        impl.DATA_LAYOUT = 'forum'
        impl.main()
        return

    # No scenario: fall through to the underlying argparse help
    sys.argv = [sys.argv[0]] + remaining
    spec.loader.exec_module(impl)
    impl.main()


if __name__ == '__main__':
    main()
