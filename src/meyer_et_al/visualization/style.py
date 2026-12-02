"""Shared plot style. Importing it does not choose a matplotlib backend."""

# Plot style, matching the lab's plot_lifetime_simple.py.
LINE = "black"
CS_SHADE = "#DCDCDCE2"  # light gray fill over the CS window
# Group colors, in the order groups are listed (sorted by name). The first two
# match plot_lifetime_simple.py (black, then red).
GROUP_COLORS = ("black", "tab:red", "tab:blue", "tab:green", "tab:purple", "tab:orange")
STYLE = {
    "font.family": "sans-serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "axes.labelcolor": "black",
    "axes.edgecolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
}
