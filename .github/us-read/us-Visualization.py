import plotly.graph_objects as go

# App-v2 design tokens (policyengine-design-system).
PRIMARY = "#319795"   # colors.primary[500]
GRAY = "#4B5563"      # colors.gray[600]
INK = "#101828"
INTER = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"

# earnings_grid comes from the household variation example.
fig = go.Figure()
fig.add_trace(
    go.Scatter(
        x=earnings_grid["employment_income"],
        y=earnings_grid["household_net_income"],
        mode="lines",
        name="Household net income",
        line=dict(color=PRIMARY, width=3),
    )
)
fig.add_trace(
    go.Scatter(
        x=earnings_grid["employment_income"],
        y=earnings_grid["eitc"],
        mode="lines",
        name="EITC",
        line=dict(color=GRAY, width=3),
    )
)
fig.update_layout(
    title=dict(
        text="Household net income and EITC by employment income",
        x=0.5, xanchor="center",
        font=dict(family=INTER, size=16, color=INK),
    ),
    xaxis=dict(
        title=dict(text="Employment income", font=dict(family=INTER, size=13, color=INK)),
        tickformat="$,.0f",
        tickfont=dict(family=INTER, size=12, color=INK),
        showgrid=False,
        zeroline=False,
    ),
    yaxis=dict(
        title=dict(text="Amount", font=dict(family=INTER, size=13, color=INK)),
        tickformat="$,.0f",
        tickfont=dict(family=INTER, size=12, color=INK),
        gridcolor="rgba(0,0,0,0.12)",
        griddash="dash",
        zeroline=False,
    ),
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family=INTER, color=INK, size=12),
    hovermode="x unified",
    hoverlabel=dict(font=dict(family=INTER, size=12)),
    legend=dict(
        orientation="h",
        yanchor="bottom", y=-0.24,
        xanchor="center", x=0.5,
        font=dict(family=INTER, size=12, color=INK),
        entrywidth=180,
        entrywidthmode="pixels",
    ),
    margin=dict(t=70, r=40, b=90, l=90),
)
fig.show()
