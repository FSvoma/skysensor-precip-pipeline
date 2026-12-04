# Pan-European Unified Precipitation Pipeline (V2)

Open-source meteorological preprocessing pipeline combining:
- **EUMETNET OPERA NIMBUS 2 km** (RATE.h5, CC BY 4.0)
- **DWD ICON-D2 2.2 km** (15-min instantaneous prr_gsp + prs_gsp, DWD OpenData)
- **DMI HARMONIE-AROME DINI 2.0 km** (OGC EDR, DMI Free Data)
- **DWD ICON-EU 6.5 km** (southern rim fallback, DWD OpenData)
- **pySTEPS** (deterministic Lagrangian extrapolation + blending, zero synthetic noise)

Produces 33 pre-rendered transparent Web Mercator PNGs (-2 h to +6 h, 15-min cadence) and publishes them atomically via scoped upload endpoint.
