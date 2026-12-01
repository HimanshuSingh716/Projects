from src.archetype import ArchetypeModel, _context, _designs_by_archetype
from src.data import prepare


def test_archetypes_cover_all_designs():
    prepared = prepare("data/raw/hlsyn_design_space_plot_data.csv", seed=1)
    model = ArchetypeModel(n_archetypes=8)
    designs = prepared.by_benchmark[prepared.train_benchmarks[0]]
    grouped = _designs_by_archetype(designs, model)
    assert sum(map(len, grouped.values())) == len(designs)
    assert all(len(group) >= 0 for group in grouped.values())


def test_context_is_deterministic():
    prepared = prepare("data/raw/hlsyn_design_space_plot_data.csv", seed=1)
    designs = prepared.by_benchmark[prepared.train_benchmarks[0]]
    model = ArchetypeModel(n_archetypes=8)
    assert _context(designs, model) == _context(designs, model)
