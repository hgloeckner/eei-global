# %%
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
import utilities.open_data as od
import utilities.stats as ustats
import utilities.config as config
import utilities.trends as trends
# %%


berkeleyT = od.open_berkeley().to_xarray()
berkeleyT = ustats.assign_year(berkeleyT)
hadcrutT = od.open_hadcrut().to_xarray()
ipccF = od.open_ipcc_forcing().to_xarray()
ipccF05 = od.open_ipcc_forcing(config.forcing05).to_xarray()
ipccF95 = od.open_ipcc_forcing(config.forcing95).to_xarray()
ceres = od.open_ceres()
ceres = ustats.assign_year(ceres)
weighted_ceres = trends.add_weighted(ceres)

dsmet, dscmip = od.open_cmip()
dsmet = ustats.assign_year(dsmet)
dscmip = ustats.assign_year(dscmip)

# %%

alpha = 0.95  # 90% confidence interval
factor = 1.645  # factor for sigma for 90% confidence interval

data = trends.create_trend_ds(startyears=[2001, 2005], endyears=[2023.6, 2025.6])
data = trends.add_cmip_to_data(data, dscmip, forcing="piClim-histall", newvar="rfmipf")
data = trends.add_ceres(data, ceres, alpha)
data = trends.add_weighted_ceres(data, weighted_ceres, alpha)

data = trends.add_forcing_trend(
    data,
    ipccF,
    ipccF05,
    ipccF95,
    varname="total",
    quantity="F",
    attrs=dict(long_name="dF / dt from ERF forcing", units="W m-2 dec-1"),
)

data = trends.add_forcing_trend(
    data,
    ipccF,
    ipccF05,
    ipccF95,
    varname="aerosol",
    quantity="F",
    components=["aerosol"],
    attrs=dict(long_name="dF / dt from ERF aerosol forcing", units="W m-2 dec-1"),
)

data = trends.add_data_trend(
    data,
    berkeleyT,
    varname="monthly_anomaly",
    quantity="T",
    alpha=alpha,
    attrs=dict(long_name="dT / dt from Berkeley", units="K dec-1"),
)
data = trends.add_data_trend(
    data,
    hadcrutT,
    varname="Tsfc",
    quantity="T",
    alpha=alpha,
    attrs=dict(long_name="dT / dt from HadCRUT", units="K dec-1"),
)
data = trends.add_manual(data, factor)

sherwood_lambda = xr.DataArray(
    np.array([[-1.3, np.nan], [-1.9, np.nan], [0.6, np.nan]]),
    dims=["rad", "value"],
    coords=dict(
        rad=["net", "lw net", "sw net"],
        value=["mean", "err"],
    ),
)
data = data.assign(
    theoryr=sherwood_lambda
    * data.Tmonthly_anomaly.expand_dims({"rad": sherwood_lambda.rad})
)


# %%
def plot_forcing(
    ax,
    data,
    startyear,
    endyear,
    varname,
    marker,
    facecolor,
    xidx,
    alpha,
    xshift,
    **kwargs,
):
    ax.errorbar(
        xidx / (nxticks + 1) + xshift,
        data[varname].sel(value="mean").sel(startyear=startyear, endyear=endyear),
        yerr=np.array(
            [
                [
                    data[varname]
                    .sel(value=err)
                    .sel(startyear=startyear, endyear=endyear)
                    for err in ["errlo", "errhi"]
                ]
            ]
        ).T,
        marker=marker,
        color=colors["net"],
        alpha=alpha,
        markerfacecolor=facecolor,
        **kwargs,
    )


def plot_sym_trends(
    ax,
    xval,
    data,
    rad,
    startyear,
    endyear,
    varname,
    marker,
    facecolor,
    alpha,
    **kwargs,
):
    ax.errorbar(
        xval,
        data[varname]
        .sel(rad=rad, value="mean")
        .sel(startyear=startyear, endyear=endyear),
        data[varname]
        .sel(rad=rad, value="err")
        .sel(startyear=startyear, endyear=endyear),
        marker=marker,
        color=colors[rad],
        alpha=alpha,
        markerfacecolor=facecolor,
        **kwargs,
    )


def calc_residual(data, nvar, rvar, fvar, rad, startyear, endyear):
    seldict = dict(startyear=startyear, endyear=endyear)
    mean = (data[nvar] - data[rvar] - data[fvar]).sel(value="mean", **seldict)
    symerr = (data[nvar] ** 2 + data[rvar] ** 2).sel(value="err", rad=rad, **seldict)
    if fvar != "Ftotal":
        return mean.sel(rad=rad), np.sqrt(
            symerr + data[fvar].sel(value="err", rad=rad, **seldict) ** 2
        )
    else:
        return mean.sel(rad=rad), [
            [np.sqrt(symerr + data[fvar].sel(value="errhi", **seldict) ** 2)],
            [np.sqrt(symerr + data[fvar].sel(value="errlo", **seldict) ** 2)],
        ]


# %%
eps = 0.08
nxticks = 4
npanels = 3
nx = (nxticks - 1) * npanels
colors = {
    "net": "k",
    "lw net": "orangered",
    "sw net": "teal",
    "net cre": "k",
    "lw cre": "orangered",
    "sw cre": "teal",
    "net cs": "k",
    "lw cs": "orangered",
    "sw cs": "teal",
}
startyear = 2001
endyear = 2023.6
labels = dict(
    ceres=r"CERES $\frac{\mathrm{d}N}{\mathrm{d}t}$",
    Ftotal=r"ERF (IPCC AR6) $\frac{\mathrm{d}F}{\mathrm{d}t}$",
    rfmipf=r"RFMIP $\frac{\mathrm{d}F}{\mathrm{d}t}$, AMIP $\frac{\mathrm{d}R}{\mathrm{d}t}$",
    cnnrp=r"CNN $\frac{\mathrm{d}R}{\mathrm{d}t}$",
    amiprp="",
    theoryr=r"Sherwood $\lambda \frac{\mathrm{d}T}{\mathrm{d}t}$",
    ceres_weighted=r"CERES weighted Loeb et al (2024)",
)


kwargs = dict(
    linestyle="",
    markersize=6,
    markeredgewidth=1,
)
ekwargs = dict(
    elinewidth=1,
    linestyle="",
    markeredgewidth=1,
    markersize=6,
)

nxticks = 4
npanels = 1
nx = (nxticks - 1) * npanels

cw = 190 / 25.4
sns.set_context("paper")
fig, axes = plt.subplots(figsize=(cw, cw), nrows=3, sharex=True, sharey=True)

# plot CERES N, RFMIP F and AMIP R+P trends
for varname, marker, facecolor, xidx, alpha, xshift in [
    ("ceres", "s", None, 1, 1, -0.03),
    ("ceres_weighted", "s", "white", 1, 1, 0.03),
    ("rfmipf", None, None, 2, 1, 0),
    ("amiprp", None, None, 3, 1, 0),
    ("cnnrp", "o", None, 3, 0.5, 0.03),
    ("theoryr", "P", None, 3, 1, -0.03),
]:
    for idx, rad in enumerate(
        [
            "net",
            "lw net",
            "sw net",
            "net cre",
            "lw cre",
            "sw cre",
            "net cs",
            "lw cs",
            "sw cs",
        ]
    ):
        if idx == 3:
            label = labels[varname]
        else:
            label = ""
        ax = axes[idx // 3]
        plot_sym_trends(
            ax,
            idx % 3 + xidx / (nxticks + 1) + xshift,
            data,
            rad,
            startyear,
            endyear,
            varname,
            marker,
            facecolor,
            alpha,
            label=label,
            **ekwargs,
        )

for rvar, cnnmarker, xshift in [("amiprp", "", 0.0), ("cnnrp", "o", 0.06)]:
    for nvar, nmarker, facecolor, nxshift in [
        ("ceres", "", None, 0),
        ("ceres_weighted", "s", "white", 0.03),
    ]:
        for idx, cld in enumerate(["net", "cre", "cs"]):
            ax = axes[idx]
            for radidx, rad in enumerate(["net", "lw", "sw"]):
                if cld == "net" and rad == "net":
                    varname = "net"
                    marker = cnnmarker
                else:
                    varname = f"{rad} {cld}"
                    marker = nmarker
                mean, err = calc_residual(
                    data, nvar, rvar, "rfmipf", varname, startyear, endyear
                )

                ax.errorbar(
                    (radidx + 1 - 1 / (nxticks + 1)) + nxshift + xshift,
                    mean,
                    err,
                    marker=marker,
                    markerfacecolor=facecolor,
                    color=colors[varname],
                    **ekwargs,
                )
            if cld == "net":
                cld = "total"
            elif cld == "cre":
                cld = "CRE / cloud"
            else:
                cld = "clear-sky"

            ax.set_title(cld, loc="left", fontsize=12, pad=5)

plot_forcing(
    axes[0],
    data,
    startyear,
    endyear,
    "Ftotal",
    "D",
    None,
    2,
    1,
    -0.03,
    label=labels["Ftotal"],
    **ekwargs,
)
mean, err = calc_residual(data, "ceres", "amiprp", "Ftotal", "net", startyear, endyear)
axes[0].errorbar(
    1 - 1 / (nxticks + 1) + 0.03,
    mean,
    err,
    marker="D",
    color=colors["net"],
    **ekwargs,
)


for ax in axes:
    ax.axhline(0, color="grey", lw=0.5, ls=":")
    for i in range(9):
        if i % 3 == 0:
            color = "k"
            lw = 0.0  # 7
        else:
            lw = 0.5
            color = "grey"
        ax.axvline(i, color=color, lw=lw, ls="-")

    ax.spines["bottom"].set_linewidth(0.5)
    ax.spines["left"].set_linewidth(0.5)
    ax.xaxis.set_tick_params(width=0.5, length=5)
    ax.yaxis.set_tick_params(width=0.5, length=5)
    ax.tick_params(axis="x", which="major", labelsize=14)
    ax.tick_params(axis="y", which="major", labelsize=10)
    ax.set_ylabel("W m$^{-2}$ dec$^{-1}$")

ax = axes[0]
ax.set_xlim(0, nx)
ax.set_xticks(
    np.concatenate(
        [i + (1 / (nxticks + 1)) * np.arange(1, (nxticks + 1)) for i in range(nx)]
    ),
    labels=[
        r"$\frac{\mathrm{d}N}{\mathrm{d}t}$",
        r"$\frac{\mathrm{d}F}{\mathrm{d}t}$",
        # "$\dot{T}$",
        # r"$\lambda\frac{\mathrm{d}T}{\mathrm{d}t}$",
        r"$\frac{\mathrm{d}R}{\mathrm{d}t}$",
        r"$\mathrm{r}$",
    ]
    * nx,
    fontsize=14,
)
for idx, (text, c) in enumerate(
    [
        ("Net", colors["net cs"]),
        ("Longwave", colors["lw cs"]),
        ("Shortwave", colors["sw cs"]),
    ]
):
    for i in range(npanels):
        ax.text(
            x=i * 3 + idx + 0.5,
            y=1.15,
            s=text,
            horizontalalignment="center",
            color=c,
            fontsize=12,
        )
sns.despine()

handles, leglabels = axes[1].get_legend_handles_labels()
h0, l0 = axes[0].get_legend_handles_labels()
axes[1].legend(
    handles + h0,
    leglabels + l0,
    fontsize=10,
    bbox_to_anchor=(1.15, 1.26),
    ncols=2,
    frameon=True,
    loc="upper right",
)


ax.fill_between(
    [0, 1],
    -eps,
    eps,
    color="grey",
    alpha=0.2,
)
fig.savefig("../graphics/NFRr_rows.pdf", bbox_inches="tight")


# %%
kwargs = dict(
    linestyle="",
    markersize=4,
    markeredgewidth=1,
)
ekwargs = dict(
    elinewidth=0.8,
    linestyle="",
    markeredgewidth=1,
    markersize=4,
)

fig, ax = plt.subplots(figsize=(cw, 0.5 * cw))


# plot CERES N, RFMIP F and AMIP R+P trends
for varname, marker, facecolor, xidx, alpha, xshift in [
    ("ceres", "s", None, 1, 1, 0),
    ("rfmipf", None, None, 2, 1, 0),
    ("amiprp", None, None, 3, 1, 0),
    ("cnnrp", "o", None, 3, 0.5, 0.03),
    ("theoryr", "P", None, 3, 1, -0.03),
]:
    for idx, rad in enumerate(
        [
            "net",
            "lw net",
            "sw net",
        ]
    ):
        if idx == 0:
            label = labels[varname]
        else:
            label = ""
        ax.errorbar(
            idx + xidx / (nxticks + 1) + xshift,
            data[varname]
            .sel(rad=rad, value="mean")
            .sel(startyear=startyear, endyear=endyear),
            data[varname]
            .sel(rad=rad, value="err")
            .sel(startyear=startyear, endyear=endyear),
            marker=marker,
            color=colors[rad],
            alpha=alpha,
            label=label,
            **ekwargs,
        )

plot_forcing(
    ax,
    data,
    startyear,
    endyear,
    "Ftotal",
    "D",
    None,
    2,
    1,
    -0.03,
    label=labels["Ftotal"],
    **ekwargs,
)

# plot residual

for idx, cld in enumerate(["net"]):
    for radidx, rad in enumerate(["net", "lw", "sw"]):  #
        if cld == "net" and rad == "net":
            varname = "net"
        else:
            varname = f"{rad} {cld}"
        mean, err = calc_residual(
            data, "ceres", "amiprp", "rfmipf", varname, startyear, endyear
        )
        ax.errorbar(
            (radidx + 1 - 1 / (nxticks + 1)),
            mean,
            err,
            marker="",
            markerfacecolor=facecolor,
            color=colors[varname],
            **ekwargs,
        )
for radidx, rad in enumerate(["lw", "sw"]):
    varname = f"{rad} net"
    mean, err = calc_residual(
        data, "ceres", "cnnrp", "rfmipf", varname, startyear, endyear
    )
    ax.errorbar(
        (radidx + 2 - 1 / (nxticks + 1)) + 0.03,
        mean,
        err,
        marker="o",
        color=colors[varname],
        **ekwargs,
    )

for rvar, cnnmarker, xshift in [("amiprp", "D", 0.03), ("cnnrp", "o", 0.06)]:
    mean, err = calc_residual(data, "ceres", rvar, "Ftotal", "net", startyear, endyear)
    ax.errorbar(
        1 - 1 / (nxticks + 1) + xshift,
        mean,
        err,
        marker=cnnmarker,
        color=colors["net"],
        **ekwargs,
    )

ax.set_title("total", loc="left", fontsize=12, pad=5)

ax.set_xlim(0, nx)
ax.legend()
ax.axhline(0, color="grey", lw=0.5, ls=":")
for i in range(9):
    if i % 3 == 0:
        color = "k"
        lw = 0.7
    else:
        lw = 0.5
        color = "grey"
    ax.axvline(i, color=color, lw=lw, ls="-")

ax.set_xticks(
    np.concatenate(
        [i + (1 / (nxticks + 1)) * np.arange(1, (nxticks + 1)) for i in range(nx)]
    ),
    labels=[
        r"$\frac{\mathrm{d}N}{\mathrm{d}t}$",
        r"$\frac{\mathrm{d}F}{\mathrm{d}t}$",
        # "$\dot{T}$",
        # r"$\lambda\frac{\mathrm{d}T}{\mathrm{d}t}$",
        r"$\frac{\mathrm{d}R}{\mathrm{d}t}$",
        r"$\mathrm{r}$",
    ]
    * nx,
    fontsize=8,
)


for idx, (text, c) in enumerate(
    [
        ("Net", colors["net cs"]),
        ("Longwave", colors["lw cs"]),
        ("Shortwave", colors["sw cs"]),
    ]
):
    for i in range(npanels):
        ax.text(
            x=i * 3 + idx + 0.5,
            y=1.15,
            s=text,
            horizontalalignment="center",
            color=c,
            fontsize=8,
        )

ax.tick_params(axis="both", which="major", labelsize=8)
ax.set_ylabel("W m$^{-2}$ dec$^{-1}$")
sns.despine()

ax.spines["bottom"].set_linewidth(0.5)
ax.spines["left"].set_linewidth(0.5)
ax.xaxis.set_tick_params(width=0.5, length=5)
ax.yaxis.set_tick_params(width=0.5, length=5)
ax.fill_between(
    [0, 1],
    -eps,
    eps,
    color="grey",
    alpha=0.2,
)

fig.tight_layout()

ax.legend(
    fontsize=8, loc="lower right", ncols=2, bbox_to_anchor=(1.06, 0.0), frameon=True
)
fig.savefig("../graphics/NFR.pdf", bbox_inches="tight")

# %%

kwargs = dict(
    linestyle="",
    markersize=6,
    markeredgewidth=1,
)
ekwargs = dict(
    elinewidth=0.8,
    linestyle="",
    markeredgewidth=1,
    markersize=6,
)
rad = "net"

fig, ax = plt.subplots(figsize=(cw, 0.5 * cw))

for varname, marker, facecolor, xidx, alpha, xshift in [
    ("ceres", "s", None, 1, 1, 0),
    ("rfmipf", None, None, 2, 1, 0),
    ("amiprp", None, None, 3, 1, 0),
    ("cnnrp", "o", None, 3, 0.5, 0.03),
    ("theoryr", "P", None, 3, 1, -0.03),
]:
    label = labels[varname]
    ax.errorbar(
        xidx / (nxticks + 1) + xshift,
        data[varname]
        .sel(rad=rad, value="mean")
        .sel(startyear=startyear, endyear=endyear),
        data[varname]
        .sel(rad=rad, value="err")
        .sel(startyear=startyear, endyear=endyear),
        marker=marker,
        color=colors[rad],
        alpha=alpha,
        label=label,
        **ekwargs,
    )
plot_forcing(
    ax,
    data,
    startyear,
    endyear,
    "Ftotal",
    "D",
    None,
    2,
    1,
    -0.03,
    label=labels["Ftotal"],
    **ekwargs,
)

for idx, cld in enumerate(["net"]):
    varname = "net"
    mean, err = calc_residual(
        data, "ceres", "amiprp", "rfmipf", varname, startyear, endyear
    )
    ax.errorbar(
        1 - 1 / (nxticks + 1) - 0.03,
        mean,
        err,
        marker="",
        markerfacecolor=facecolor,
        color=colors[varname],
        **ekwargs,
    )


for rvar, cnnmarker, xshift in [("amiprp", "D", 0.0), ("cnnrp", "o", 0.03)]:
    mean, err = calc_residual(data, "ceres", rvar, "Ftotal", "net", startyear, endyear)
    ax.errorbar(
        1 - 1 / (nxticks + 1) + xshift,
        mean,
        err,
        marker=cnnmarker,
        color=colors["net"],
        **ekwargs,
    )


ax.set_title("total", loc="left", fontsize=12, pad=5)

ax.set_xlim(0, 1)
ax.legend(loc="lower left", ncols=2, fontsize=10, columnspacing=0.1)
ax.axhline(0, color="grey", lw=0.5, ls=":")

ax.axvline(1, color=color, lw=lw, ls="-")

ax.set_xticks(
    np.concatenate([(1 / (nxticks + 1)) * np.arange(1, (nxticks + 1))]),
    labels=[
        r"$\frac{\mathrm{d}N}{\mathrm{d}t}$",
        r"$\frac{\mathrm{d}F}{\mathrm{d}t}$",
        # "$\dot{T}$",
        # r"$\lambda\frac{\mathrm{d}T}{\mathrm{d}t}$",
        r"$\frac{\mathrm{d}R}{\mathrm{d}t}$",
        r"$\mathrm{r}$",
    ],
)


ax.tick_params(axis="both", which="major", labelsize=16)
ax.tick_params(axis="y", which="major", labelsize=12)
ax.set_ylabel("W m$^{-2}$ dec$^{-1}$", fontsize=16)
sns.despine()

ax.spines["bottom"].set_linewidth(0.5)
ax.spines["left"].set_linewidth(0.5)
ax.xaxis.set_tick_params(width=0.5, length=5)
ax.yaxis.set_tick_params(width=0.5, length=5)
ax.fill_between(
    [0, 1],
    -eps,
    eps,
    color="grey",
    alpha=0.2,
)

fig.tight_layout()

fig.savefig("../graphics/NFR_net.pdf", bbox_inches="tight", transparent=True)
