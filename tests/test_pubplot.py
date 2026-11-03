"""Figure style: exact printed widths (publication-plots skill), palette semantics, label spacing helper."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from mef import pubplot as pp


@pytest.mark.parametrize("key,mm", [("single", 85), ("onehalf", 114), ("double", 178), ("text", 160)])
def test_figure_width_is_exact(key, mm):
    pp.set_style()
    fig, _ = pp.figure(key, 0.5)
    assert fig.get_size_inches()[0] * 25.4 == pytest.approx(mm, abs=0.01)
    plt.close(fig)


def test_one_meaning_one_colour():
    """Regimes and gas groups must not share a colour (a reader would confuse them)."""
    colours = {**{f"regime_{k}": v for k, v in pp.REGIME.items()},
               **{f"gas_{k}": v for k, v in pp.GAS_GROUP.items()}}
    assert len(set(map(str.lower, colours.values()))) == len(colours)


def test_spread_keeps_order_and_gap():
    ys = [0.63, 0.57, 0.565, 0.55, 0.35]
    out = pp.spread(ys, 0.075)
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    assert all(out[order[j]] - out[order[j - 1]] >= 0.075 - 1e-12 for j in range(1, len(order)))
    assert pp.spread([1.0, 2.0], 0.1) == [1.0, 2.0]          # nothing to move


def test_bound_labels_avoid_the_series():
    """A bound label goes on the side and face of its line that the data leave free."""
    pp.set_style()
    fig, ax = plt.subplots()
    ax.set_ylim(0, 1)
    # data crowd the right side just above the lower bound, so the label must move to the left or below
    pp.bound_labels(ax, [(0.4, "lo"), (0.9, "hi")], left_ys=[0.6], right_ys=[0.45, 0.46, 0.47])
    lo = next(t for t in ax.texts if t.get_text() == "lo")
    assert lo.get_ha() == "left" or lo.get_va() == "top"
    hi = next(t for t in ax.texts if t.get_text() == "hi")
    assert hi.get_ha() == "right" and hi.get_va() == "bottom"            # free everywhere but the top edge: right, above
    plt.close(fig)


def test_bound_label_goes_on_the_line_when_above_and_below_are_blocked():
    pp.set_style()
    fig, ax = plt.subplots()
    ax.set_ylim(0, 1)
    # a series just above and one just below the line on both sides, but nothing at the line itself
    pp.bound_labels(ax, [(0.5, "mid")], left_ys=[0.57, 0.43], right_ys=[0.57, 0.43])
    t = next(t for t in ax.texts if t.get_text() == "mid")
    assert t.get_va() == "center" and t.get_bbox_patch() is not None
    plt.close(fig)
