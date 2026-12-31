import json

import pytest

from casahl import benchmark


@pytest.fixture
def catalog():
    return {f'{suite}-{i}': benchmark.Task(suite, 450 + i)
            for suite, size in benchmark.SUITES.items() for i in range(size)}


def episode(catalog, task, seed, success=False, **changes):
    horizon = catalog[task].horizon
    return dict(task=task, seed=seed, split='pretrain', full_horizon=True, policy_sha256='a' * 64,
                success=success, max_steps=horizon, step=1 if success else horizon) | changes


def test_complete_macro_average_is_weighted_by_task_count(catalog):
    rows = [episode(catalog, name, seed, task.suite == 'atomic_seen', observation_mode='rgbd')
            for name, task in catalog.items() for seed in range(50)]
    report = benchmark.summarize(rows, catalog)
    assert report['observation_mode'] == 'rgbd'
    assert report['overall']['score'] == 18 / 50
    assert report['overall']['complete_tasks'] == 50
    assert report['overall']['successes'] == 900
    assert report['suites']['atomic_seen']['score'] == 1.0
    assert report['suites']['composite_seen']['score'] == 0.0
    assert report['suites']['composite_unseen']['score'] == 0.0

    missing = benchmark.summarize(rows[:-1], catalog)
    assert missing['overall']['score'] is None
    assert missing['overall']['complete_tasks'] == 49
    assert missing['suites']['composite_unseen']['score'] is None
    assert missing['suites']['atomic_seen']['score'] == 1.0


def test_development_subset_reports_task_mean_and_partial_coverage(catalog):
    first, second, third, *_ = catalog
    rows = [episode(catalog, first, 1, True), episode(catalog, first, 2, True),
            episode(catalog, second, 1, observation_mode='rgb')]
    result = benchmark.summarize(rows, catalog)
    assert result['observation_mode'] == 'rgb'
    assert result['overall']['observed_task_mean'] == 0.5
    assert result['overall']['observed_tasks'] == 2
    assert result['overall']['score'] is None
    assert result['tasks'][first]['successes'] == 2
    assert result['tasks'][third]['success_rate'] is None
    assert result['suites']['composite_seen']['observed_task_mean'] is None


def test_paired_comparison_reports_gains_and_regressions_without_new_tasks(catalog):
    first, second, added, *_ = catalog
    baseline = [episode(catalog, first, 0), episode(catalog, first, 1, True),
                episode(catalog, second, 0)]
    current = [dict(r, success=not r['success'], step=catalog[r['task']].horizon)
               for r in reversed(baseline)]
    current.append(episode(catalog, added, 1))
    result = benchmark.compare_rounds(baseline, current, catalog)
    assert result['totals'] == dict(previous=1, current=2, episodes=3, gained=2, lost=1)
    assert result['added_tasks'] == [added]
    assert result['task_means'] == dict(previous=.25, current=.75)
    assert result['change'] == .5
    assert result['tasks'][first]['lost'] == 1


@pytest.mark.parametrize('change', [
    {'seed': 99}, {'protocol': 'pretrain50'}, {'observation_mode': 'rgbd'},
    {'full_horizon': False}, {'step': 100}, {'max_steps': 700},
])
def test_paired_comparison_rejects_incompatible_records(catalog, change):
    baseline = episode(catalog, next(iter(catalog)), 1)
    with pytest.raises(ValueError):
        benchmark.compare_rounds([baseline], [baseline | change], catalog)
    with pytest.raises(ValueError, match='missing task'):
        benchmark.compare_rounds([baseline], [episode(catalog, list(catalog)[1], 1)], catalog)


def test_early_failure_or_different_limit_disqualifies_full_score(catalog):
    first = next(iter(catalog))
    rows = [episode(catalog, first, seed) for seed in range(50)]
    assert not benchmark.summarize([dict(r, full_horizon=False) for r in rows],
                                   catalog)['tasks'][first]['complete']
    assert not benchmark.summarize([dict(r, max_steps=500) for r in rows], catalog)['tasks'][first]['complete']
    assert not benchmark.summarize(rows + [episode(catalog, first, 50)], catalog)['tasks'][first]['complete']
    rows[1]['step'] = 30
    assert not benchmark.summarize(rows, catalog)['tasks'][first]['complete']


def test_fixed_protocol_requires_exact_test_seeds_and_same_metadata(catalog):
    rows = [episode(catalog, name, seed, protocol='pretrain50', protocol_sha256='c' * 64)
            for name in catalog for seed in range(20, 50)]
    report = benchmark.summarize(rows, catalog)
    assert report['protocol'] == 'pretrain50' and report['episodes_per_task'] == 30
    assert report['overall']['score'] == 0.0 and report['overall']['episodes'] == 1500
    rows[0]['seed'] = 19
    assert benchmark.summarize(rows, catalog)['overall']['score'] is None
    rows[0]['seed'] = 20
    rows[0]['protocol_sha256'] = 'd' * 64
    with pytest.raises(ValueError, match='mixed evaluation protocols'):
        benchmark.summarize(rows, catalog)
    for row in rows:
        del row['protocol_sha256']
    assert benchmark.summarize(rows, catalog)['overall']['score'] is None


@pytest.mark.parametrize('changes', [
    {'task': 'Unknown'}, {'seed': 0}, {'split': 'target'}, {'status': 'partial'},
    {'policy_sha256': 'b' * 64}, {'observation_mode': 'rgbd'}, {'observation_mode': 'other'},
    {'success': 1}, {'step': 0}, {'max_steps': 900}, {'split': 'pretrain50'},
])
def test_reject_mixed_or_invalid_episodes(catalog, changes):
    name = next(iter(catalog))
    rows = [episode(catalog, name, 0), episode(catalog, name, 1) | changes]
    with pytest.raises(ValueError):
        benchmark.summarize(rows, catalog)


def test_cli_manifest_and_legacy_nested_native_results(tmp_path, catalog, capsys):
    cases = [dict(case_id=f'target50-{i}', match=dict(task_name=name, suite=task.suite,
                  official_horizon=task.horizon, split='pretrain'))
             for i, (name, task) in enumerate(reversed(catalog.items()))]
    manifest = tmp_path / 'cases.json'
    manifest.write_text(json.dumps(dict(cases=cases)))
    assert benchmark.task_catalog(manifest) == catalog

    name = next(iter(catalog))
    path = tmp_path / 'round' / name / 'node0' / 'seed5'
    path.mkdir(parents=True)
    legacy = episode(catalog, name, 5, True)
    del legacy['task']
    (path / 'summary.json').write_text(json.dumps(legacy))
    benchmark.main([str(tmp_path), '--cases', str(manifest), '--task', name])
    report = json.loads(capsys.readouterr().out)
    assert report['tasks'][name]['successes'] == 1
    assert report['overall']['score'] is None
    manifest.write_text(json.dumps(dict(cases=cases[:-1])))
    with pytest.raises(ValueError, match='Target50'):
        benchmark.task_catalog(manifest)
