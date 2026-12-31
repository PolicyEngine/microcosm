import plotly.graph_objects as go
import policyengine as pe
from policyengine.core import Simulation
from policyengine.outputs import calculate_decile_impacts

# Baseline + reform over the calibrated microdata.
datasets = pe.us.ensure_datasets(
    years=[2026],
    data_folder="./data",
)
dataset = next(iter(datasets.values()))

baseline = Simulation(dataset=dataset, tax_benefit_model_version=pe.us.model)
reformed = Simulation(
    dataset=dataset,
    tax_benefit_model_version=pe.us.model,
    policy={"gov.irs.deductions.standard.amount.SINGLE": 30950},
)

# Decile-level mean change in household net income.
impacts = calculate_decile_impacts(
    baseline_simulation=baseline,
    reform_simulation=reformed,
    income_variable="household_net_income",
)
df = impacts.dataframe.dropna(subset=["absolute_change"]).sort_values("decile")

# App-v2 design tokens:
#   primary[500] = #319795 (teal) for positive, gray[600] = #4B5563 for negative.
PRIMARY = "#319795"
GRAY = "#4B5563"
INTER = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

SYMBOL = "$"
bar_colors = [PRIMARY if v >= 0 else GRAY for v in df["absolute_change"]]
bar_labels = [f"{SYMBOL}{v:,.0f}" for v in df["absolute_change"]]

fig = go.Figure(
    go.Bar(
        x=df["decile"].astype(str),
        y=df["absolute_change"],
        marker=dict(color=bar_colors),
        text=bar_labels,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="Decile %{x}<br>Change: %{text}<extra></extra>",
    )
)
fig.add_hline(y=0, line=dict(color=GRAY, width=1))
fig.update_layout(
    title=dict(text="Mean household net income change by income decile", x=0.5, xanchor="center"),
    xaxis=dict(title="Income decile", showgrid=False),
    yaxis=dict(
        title="Absolute change in household income",
        tickformat=f"{SYMBOL},.0f",
        gridcolor="rgba(0,0,0,0.12)",
        griddash="dash",
        zeroline=False,
    ),
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family=INTER, color="#101828"),
    bargap=0.25,
    margin=dict(t=80, r=40, b=80, l=80),
    showlegend=False,
)
fig.show()
