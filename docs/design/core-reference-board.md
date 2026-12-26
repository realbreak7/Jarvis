# Jarvis Core — Visual Reference Board

Primary visual source for the **faceted lattice mind** Core. References inspire an original Jarvis identity; nothing here is copied as a binary asset.

## Supplied product references (authoritative)

Four images attached to the redesign task (saved under the agent assets folder during the session):

1. **Reactor Core HUD (exploded lattice)** — dense orange/cyan cognitive core with segmented bands and HUD arcs; teaches depth layering and value hierarchy (bright rim/nodes, darker body).
2. **Frontal cyan lattice sphere** — geodesic wireframe mind with soft inner glow, thick segmented block band, outer particle shell; monochromatic cyan/navy.
3. **Prior unsatisfactory dial Core** — flat instrument/radar look with even tick marks — **negative reference** (do not recreate).
4. **Layered cyan energy core** — faceted sphere, 3D block band with thickness, irregular outer energy shell; bloom without blown-out center.

## Shared visual language

- Dense faceted / geodesic lattice as the intelligence.
- Segmented rectangular block band with real thickness (not clock ticks).
- Irregular HUD arcs with gaps and independent motion.
- Soft outer particle / wireframe atmosphere.
- Cyan `#19d3e6` + deep teal/blue; amber only as ≤3–5% accent.
- Dark structured center; brightest points on edges and vertices.

## Implementation

- Three.js module: `assets/js/core3d.js` (`initCore`).
- Wordmark lives in `.core-identity` **below** `#coreStage` so geometry never covers JARVIS.
- States: boot / idle / listening / thinking / speaking / error (Bridge `data-state`).
- WebGL fallback: `.core-fallback-lattice` CSS composition.

## Explicitly rejected forms

Clock/dial/radar ticks · hollow iris blades · torus knot as hero · white nucleus · hexagonal beacon · uniform single-speed rings · generic glowing ball + thin rings.
