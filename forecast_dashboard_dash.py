import math
import os
from dash import Dash, dcc, html, Input, Output, dash_table
import plotly.graph_objects as go

CUSTOMERS = [
    {"name": "Banner Health (San Jose, CA)", "data": [320000, 437500, 555000, 677487.5, 795094, 912826]},
    {"name": "Cardinal (Fresno, CA)", "data": [3000000, 4375000, 5750000, 7144530, 8499747, 9874691]},
    {"name": "Cardon Care (Mesa, AZ)", "data": [400000, 525000, 650000, 801325, 934907, 1067187]},
    {"name": "Kaiser Permanente (Oakland, CA)", "data": [4200000, 6125000, 8050000, 9646875, 11444727, 13291797]},
    {"name": "Knight Medical (Las Vegas, NV)", "data": [1400000, 1750000, 2100000, 2445275, 2808423, 3158835]},
    {"name": "Mingleton Medical (Sparks, NV)", "data": [500000, 700000, 900000, 1079750, 1274534, 1469292]},
    {"name": "Praxis (Reno, NV)", "data": [2500000, 3062500, 3625000, 4337500, 5750000, 6775000]},
    {"name": "Southern Cal Medical (Los Angeles, CA)", "data": [4700000, 7000000, 9300000, 10980000, 12610000, 14420000]},
    {"name": "Sparrow Hospital Group (Lansing, MI)", "data": [650000, 700000, 750000, 800000, 864700, 915400]},
    {"name": "Tempe Partners (Tempe, AZ)", "data": [268000, 350000, 432000, 540010, 632706, 725410]},
]

MONTHS = ["Feb", "Mar", "Apr", "May", "Jun", "Jul"]
METHODS = ["Linear Regression", "Weighted Moving Average", "Exponential Growth", "Holt-Winters"]
COLORS = {
    "Linear Regression": "#2563eb",
    "Weighted Moving Average": "#d97706",
    "Exponential Growth": "#dc2626",
    "Holt-Winters": "#059669",
}


def fmt(v):
    return "—" if v is None else f"{round(v):,}"


def pct(v):
    return "—" if v is None else f"{v * 100:.1f}%"


def linreg(y, x_vals):
    n = len(y)
    sx = sum(x_vals)
    sy = sum(y)
    sxy = sum(v * x_vals[i] for i, v in enumerate(y))
    sx2 = sum(v * v for v in x_vals)
    slope = (n * sxy - sx * sy) / (n * sx2 - sx * sx)
    intercept = (sy - slope * sx) / n
    return slope, intercept


def linear_regression(train_y, horizons):
    x = [i + 1 for i in range(len(train_y))]
    slope, intercept = linreg(train_y, x)
    return [intercept + slope * (len(train_y) + h) for h in horizons]


def weighted_moving_avg(train_y, horizons):
    n = len(train_y)
    weights = [i + 1 for i in range(n)]
    wsum = sum(weights)
    norm = [w / wsum for w in weights]
    fcst1 = sum(v * norm[i] for i, v in enumerate(train_y))
    results = [fcst1]
    for _ in horizons[1:]:
        extended = train_y[1:] + results
        recent = extended[-n:]
        w2 = [i + 1 for i in range(len(recent))]
        w2sum = sum(w2)
        results.append(sum(v * (w2[i] / w2sum) for i, v in enumerate(recent)))
    return results


def exp_growth(train_y, horizons):
    x = [i + 1 for i in range(len(train_y))]
    ln_y = [math.log(v) for v in train_y]
    slope, intercept = linreg(ln_y, x)
    return [math.exp(intercept + slope * (len(train_y) + h)) for h in horizons]


def holt_smooth(y, alpha, beta):
    l = y[0]
    t = y[1] - y[0]
    sse = 0.0
    for i in range(1, len(y)):
        fitted = l + t
        sse += (y[i] - fitted) ** 2
        new_l = alpha * y[i] + (1 - alpha) * (l + t)
        t = beta * (new_l - l) + (1 - beta) * t
        l = new_l
    return l, t, sse


def holt_winters(train_y, horizons):
    best_a, best_b, best_sse = 0.5, 0.5, float("inf")
    a = 0.01
    while a <= 0.99:
        b = 0.01
        while b <= 0.99:
            _, _, sse = holt_smooth(train_y, a, b)
            if sse < best_sse:
                best_sse, best_a, best_b = sse, a, b
            b += 0.02
        a += 0.02

    a = max(0.01, best_a - 0.02)
    while a <= min(0.99, best_a + 0.02):
        b = max(0.01, best_b - 0.02)
        while b <= min(0.99, best_b + 0.02):
            _, _, sse = holt_smooth(train_y, a, b)
            if sse < best_sse:
                best_sse, best_a, best_b = sse, a, b
            b += 0.005
        a += 0.005

    final_l, final_t, _ = holt_smooth(train_y, best_a, best_b)
    return {
        "forecasts": [final_l + h * final_t for h in horizons],
        "alpha": best_a,
        "beta": best_b,
    }


def run_method(name, train_y, horizons):
    if name == "Linear Regression":
        return {"forecasts": linear_regression(train_y, horizons)}
    if name == "Weighted Moving Average":
        return {"forecasts": weighted_moving_avg(train_y, horizons)}
    if name == "Exponential Growth":
        return {"forecasts": exp_growth(train_y, horizons)}
    return holt_winters(train_y, horizons)


def compute_analysis(cust_idx):
    d = CUSTOMERS[cust_idx]["data"]
    holdout_train = d[:3]
    may_actual = d[3]
    full_train = d[:4]

    all_results = []
    for m in METHODS:
        hold = run_method(m, holdout_train, [1])
        full = run_method(m, full_train, [1, 2])
        may_fcst = hold["forecasts"][0]
        may_err = may_fcst - may_actual
        may_ape = abs(may_err) / may_actual
        all_results.append(
            {
                "method": m,
                "mayFcst": may_fcst,
                "mayActual": may_actual,
                "mayErr": may_err,
                "mayAPE": may_ape,
                "junFcst": full["forecasts"][0],
                "julFcst": full["forecasts"][1],
                "alpha": full.get("alpha"),
                "beta": full.get("beta"),
                "holdAlpha": hold.get("alpha"),
                "holdBeta": hold.get("beta"),
            }
        )

    best = min(all_results, key=lambda r: r["mayAPE"])
    return all_results, best


app = Dash(__name__)
app.title = "Forecast Comparison Dashboard"
server = app.server

app.layout = html.Div(
    style={
        "fontFamily": "'IBM Plex Sans', 'Segoe UI', sans-serif",
        "background": "#0f1117",
        "color": "#e2e4e9",
        "minHeight": "100vh",
        "padding": "24px",
    },
    children=[
        html.Div(
            style={"maxWidth": "980px", "margin": "0 auto"},
            children=[
                html.H1(
                    "Forecast Comparison Dashboard",
                    style={"fontSize": "24px", "margin": "0 0 4px 0"},
                ),
                html.P(
                    "Looking for Masks — SCM Case Study",
                    style={"fontSize": "13px", "color": "#6b7088", "margin": "0 0 20px 0"},
                ),
                html.Div(
                    style={
                        "display": "grid",
                        "gridTemplateColumns": "1fr 1fr",
                        "gap": "12px",
                        "padding": "14px",
                        "background": "#161822",
                        "border": "1px solid #1e2130",
                        "borderRadius": "10px",
                        "marginBottom": "18px",
                    },
                    children=[
                        html.Div(
                            children=[
                                html.Label("Customer", style={"fontSize": "12px", "color": "#8b8fa8"}),
                                dcc.Dropdown(
                                    id="customer-dropdown",
                                    options=[{"label": c["name"], "value": i} for i, c in enumerate(CUSTOMERS)],
                                    value=3,
                                    clearable=False,
                                ),
                            ]
                        ),
                        html.Div(
                            children=[
                                html.Label("Forecast Method", style={"fontSize": "12px", "color": "#8b8fa8"}),
                                dcc.Dropdown(
                                    id="method-dropdown",
                                    options=[{"label": m, "value": i} for i, m in enumerate(METHODS)],
                                    value=3,
                                    clearable=False,
                                ),
                            ]
                        ),
                    ],
                ),
                html.Div(
                    style={"display": "grid", "gridTemplateColumns": "1fr 1fr", "gap": "12px", "marginBottom": "16px"},
                    children=[
                        html.Div(
                            style={"background": "#161822", "border": "1px solid #1e2130", "borderRadius": "10px", "padding": "16px"},
                            children=[
                                html.Div("Holdout Test — May", style={"fontSize": "12px", "color": "#6b7088", "marginBottom": "8px"}),
                                html.Div(id="holdout-metrics"),
                                html.Div(id="holdout-params", style={"fontSize": "12px", "color": "#6b7088", "marginTop": "8px"}),
                            ],
                        ),
                        html.Div(
                            style={"background": "#161822", "border": "1px solid #1e2130", "borderRadius": "10px", "padding": "16px"},
                            children=[
                                html.Div("Forward Forecast", style={"fontSize": "12px", "color": "#6b7088", "marginBottom": "8px"}),
                                html.Div(id="forward-metrics"),
                                html.Div(id="forward-params", style={"fontSize": "12px", "color": "#6b7088", "marginTop": "8px"}),
                            ],
                        ),
                    ],
                ),
                html.Div(
                    style={"background": "#161822", "border": "1px solid #1e2130", "borderRadius": "10px", "padding": "16px", "marginBottom": "16px"},
                    children=[
                        dcc.Graph(id="trend-chart", config={"displayModeBar": False}),
                    ],
                ),
                html.Div(
                    style={"background": "#161822", "border": "1px solid #1e2130", "borderRadius": "10px", "padding": "16px", "marginBottom": "16px"},
                    children=[
                        html.Div(id="table-title", style={"fontSize": "12px", "color": "#6b7088", "marginBottom": "8px"}),
                        dash_table.DataTable(
                            id="methods-table",
                            columns=[
                                {"name": "Method", "id": "method"},
                                {"name": "May Fcst", "id": "mayFcst"},
                                {"name": "May Actual", "id": "mayActual"},
                                {"name": "Error", "id": "mayErr"},
                                {"name": "APE", "id": "mayAPE"},
                                {"name": "Jun Fcst", "id": "junFcst"},
                                {"name": "Jul Fcst", "id": "julFcst"},
                            ],
                            style_header={
                                "backgroundColor": "#1a1d27",
                                "color": "#8b8fa8",
                                "border": "1px solid #2d3040",
                                "fontWeight": "600",
                            },
                            style_cell={
                                "backgroundColor": "#161822",
                                "color": "#e2e4e9",
                                "border": "1px solid #1e2130",
                                "fontSize": "12px",
                                "textAlign": "right",
                                "padding": "8px",
                            },
                            style_cell_conditional=[{"if": {"column_id": "method"}, "textAlign": "left"}],
                        ),
                    ],
                ),
                html.Div(
                    style={"fontSize": "12px", "color": "#6b7088", "lineHeight": "1.7"},
                    children=[
                        html.P("Linear Regression — Fits Y = a + bt via least squares. Constant absolute growth per period."),
                        html.P("Weighted Moving Average — Linearly increasing recency weights. No trend component."),
                        html.P("Exponential Growth — Log-linear regression: ln(Y) = a + bt. Constant percentage growth."),
                        html.P("Holt-Winters — Double exponential smoothing with optimized α and β via SSE minimization."),
                    ],
                ),
            ],
        )
    ],
)


@app.callback(
    Output("holdout-metrics", "children"),
    Output("holdout-params", "children"),
    Output("forward-metrics", "children"),
    Output("forward-params", "children"),
    Output("trend-chart", "figure"),
    Output("table-title", "children"),
    Output("methods-table", "data"),
    Output("methods-table", "style_data_conditional"),
    Input("customer-dropdown", "value"),
    Input("method-dropdown", "value"),
)
def update_dashboard(cust_idx, method_idx):
    all_results, best = compute_analysis(cust_idx)
    selected = all_results[method_idx]
    d = CUSTOMERS[cust_idx]["data"]
    method = METHODS[method_idx]

    holdout_metrics = html.Div(
        [
            html.Div(f"May Forecast: {fmt(selected['mayFcst'])}"),
            html.Div(f"May Actual: {fmt(selected['mayActual'])}"),
            html.Div(f"Error: {fmt(selected['mayErr'])}"),
            html.Div(f"APE: {pct(selected['mayAPE'])}"),
        ],
        style={"fontFamily": "monospace", "fontSize": "14px", "lineHeight": "1.8"},
    )
    holdout_params = (
        f"α = {selected['holdAlpha']:.3f} · β = {selected['holdBeta']:.3f}"
        if selected["holdAlpha"] is not None
        else ""
    )

    forward_metrics = html.Div(
        [
            html.Div(f"June Forecast: {fmt(selected['junFcst'])}"),
            html.Div(f"July Forecast: {fmt(selected['julFcst'])}"),
        ],
        style={"fontFamily": "monospace", "fontSize": "14px", "lineHeight": "1.8"},
    )
    forward_params = (
        f"α = {selected['alpha']:.3f} · β = {selected['beta']:.3f}"
        if selected["alpha"] is not None
        else ""
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=MONTHS,
            y=[d[0], d[1], d[2], d[3], None, None],
            mode="lines+markers",
            name="Actual",
            line={"color": "#e2e4e9", "width": 3},
        )
    )
    for r in all_results:
        fig.add_trace(
            go.Scatter(
                x=MONTHS,
                y=[None, None, None, d[3], r["junFcst"], r["julFcst"]],
                mode="lines+markers",
                name=r["method"],
                line={
                    "color": COLORS[r["method"]],
                    "width": 3 if r["method"] == method else 1.5,
                    "dash": "dash",
                },
                opacity=1.0 if r["method"] == method else 0.35,
                connectgaps=True,
            )
        )
    fig.add_vline(x="May", line_dash="dash", line_color="#2d3040")
    fig.update_layout(
        paper_bgcolor="#161822",
        plot_bgcolor="#161822",
        font={"color": "#e2e4e9"},
        legend={"orientation": "h"},
        margin={"l": 20, "r": 20, "t": 10, "b": 10},
        xaxis={"gridcolor": "#1e2130"},
        yaxis={"gridcolor": "#1e2130", "tickformat": ",.0f"},
    )

    table_data = [
        {
            "method": r["method"] + (" (Best)" if r["method"] == best["method"] else ""),
            "mayFcst": fmt(r["mayFcst"]),
            "mayActual": fmt(r["mayActual"]),
            "mayErr": fmt(r["mayErr"]),
            "mayAPE": pct(r["mayAPE"]),
            "junFcst": fmt(r["junFcst"]),
            "julFcst": fmt(r["julFcst"]),
        }
        for r in all_results
    ]

    style_data_conditional = [
        {
            "if": {"row_index": method_idx},
            "backgroundColor": "#1e2130",
            "fontWeight": "600",
        },
        {
            "if": {"filter_query": '{method} contains "(Best)"', "column_id": "method"},
            "color": "#10b981",
        },
    ]

    title = f"All Methods — {CUSTOMERS[cust_idx]['name']}"
    return holdout_metrics, holdout_params, forward_metrics, forward_params, fig, title, table_data, style_data_conditional


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "8050")), debug=False)
