// TestOps Design Agent — Figma plugin (compiled JS).
// Source of truth is code.ts. This is the file Figma actually loads
// (see manifest.json "main": "code.js"). It's written as plain ES2017
// so you don't need a build step — just `Plugins → Development →
// Import plugin from manifest…` and point at manifest.json.

figma.showUI(__html__, { width: 360, height: 260 });

function hexToRGB(hex) {
  const h = (hex || "#000000").replace("#", "");
  const n = h.length === 3
    ? h.split("").map((c) => c + c).join("")
    : h.padEnd(6, "0").slice(0, 6);
  return {
    r: parseInt(n.slice(0, 2), 16) / 255,
    g: parseInt(n.slice(2, 4), 16) / 255,
    b: parseInt(n.slice(4, 6), 16) / 255,
  };
}

function solid(hex) { return { type: "SOLID", color: hexToRGB(hex) }; }
function uiLog(text) { figma.ui.postMessage({ type: "log", text }); }

async function ensureFont(family, style) {
  try {
    await figma.loadFontAsync({ family: family || "Inter", style: style || "Regular" });
    return { family: family || "Inter", style: style || "Regular" };
  } catch (e) {
    await figma.loadFontAsync({ family: "Inter", style: "Regular" });
    return { family: "Inter", style: "Regular" };
  }
}

async function buildNode(spec) {
  switch (spec.type) {
    case "FRAME":             return await buildFrame(spec);
    case "TEXT":              return await buildText(spec);
    case "RECT":              return buildRect(spec);
    case "IMAGE_PLACEHOLDER": return buildPlaceholder(spec);
    case "COMPONENT_REF":     return buildComponentRef(spec);
    default:
      uiLog("Unknown node type: " + spec.type);
      return null;
  }
}

async function buildFrame(spec) {
  const frame = figma.createFrame();
  frame.name = spec.name || "Frame";
  if (spec.width && spec.height) frame.resize(spec.width, spec.height);
  if (spec.fill) frame.fills = [solid(spec.fill)];
  if (spec.stroke) frame.strokes = [solid(spec.stroke)];
  if (spec.cornerRadius != null) frame.cornerRadius = spec.cornerRadius;

  const useAutoLayout = spec.layout && spec.layout !== "NONE";
  if (useAutoLayout) {
    frame.layoutMode = spec.layout;
    const pad = spec.padding != null ? spec.padding : 0;
    frame.paddingLeft = pad; frame.paddingRight = pad;
    frame.paddingTop  = pad; frame.paddingBottom = pad;
    frame.itemSpacing = spec.gap != null ? spec.gap : 0;
    frame.primaryAxisSizingMode = "FIXED";
    frame.counterAxisSizingMode = "FIXED";
  } else {
    // Absolute positioning — zero out padding so children sit flush.
    frame.paddingLeft = 0; frame.paddingRight = 0;
    frame.paddingTop  = 0; frame.paddingBottom = 0;
  }

  for (const child of (spec.children || [])) {
    const node = await buildNode(child);
    if (node) {
      frame.appendChild(node);
      // For absolute-positioned frames, apply explicit x/y from spec.
      // Must be set AFTER appendChild (node must be in the tree first).
      if (!useAutoLayout) {
        if (child.x != null) node.x = child.x;
        if (child.y != null) node.y = child.y;
      }
    }
  }
  return frame;
}

async function buildText(spec) {
  const family = spec.fontFamily || "Inter";
  const weight = spec.fontWeight != null ? spec.fontWeight : 400;
  const style  = weight >= 700 ? "Bold" : weight >= 500 ? "Medium" : "Regular";
  const font = await ensureFont(family, style);

  const t = figma.createText();
  t.fontName = font;
  t.fontSize = spec.fontSize || 14;
  t.characters = spec.text || "";
  if (spec.textColor) t.fills = [solid(spec.textColor)];
  t.name = spec.name || (spec.text ? spec.text.slice(0, 24) : "Text");
  if (spec.width) t.resize(spec.width, t.height);
  return t;
}

function buildRect(spec) {
  const r = figma.createRectangle();
  r.name = spec.name || "Rect";
  r.resize(spec.width || 100, spec.height || 40);
  r.fills = [solid(spec.fill || "#E5E7EB")];
  if (spec.stroke) r.strokes = [solid(spec.stroke)];
  if (spec.cornerRadius != null) r.cornerRadius = spec.cornerRadius;
  return r;
}

function buildPlaceholder(spec) {
  const f = figma.createFrame();
  f.name = "🖼 " + (spec.name || "Image");
  f.resize(spec.width || 120, spec.height || 120);
  f.fills = [solid("#F3F4F6")];
  f.strokes = [solid("#9CA3AF")];
  f.strokeWeight = 1;
  f.dashPattern = [4, 4];
  if (spec.cornerRadius != null) f.cornerRadius = spec.cornerRadius;
  return f;
}

function buildComponentRef(spec) {
  const f = figma.createFrame();
  f.name = "⚛ " + (spec.componentName || spec.name || "Component");
  f.resize(spec.width || 160, spec.height || 40);
  f.fills = [solid("#EEF2FF")];
  f.strokes = [solid("#6366F1")];
  f.strokeWeight = 1;
  f.cornerRadius = spec.cornerRadius != null ? spec.cornerRadius : 6;
  return f;
}

figma.ui.onmessage = async (msg) => {
  if (!msg || msg.type !== "materialise") return;
  const spec = msg.spec;
  uiLog("Materialising " + spec.spec_id);

  try {
    const root = await buildNode(spec.canvas);
    if (!root) throw new Error("Root node failed to build");
    root.name = "[" + spec.ticket_id + "] " + spec.title;

    // Place to the right of existing nodes on the page.
    const page = figma.currentPage;
    let maxX = 0;
    for (const c of page.children) {
      if (c.id === root.id) continue;
      const right = c.x + (c.width || 0);
      if (right > maxX) maxX = right;
    }
    root.x = maxX + 80;
    root.y = 0;

    figma.currentPage.selection = [root];
    figma.viewport.scrollAndZoomIntoView([root]);

    const fileKey = figma.fileKey || "";
    const nodeId  = root.id;
    const encoded = encodeURIComponent(nodeId);
    const url = fileKey
      ? "https://www.figma.com/file/" + fileKey + "?node-id=" + encoded
      : "figma://node?id=" + encoded;

    figma.ui.postMessage({
      type: "ack",
      payload: {
        spec_id:   spec.spec_id,
        figma_url: url,
        node_id:   nodeId,
        file_key:  fileKey,
      },
    });
  } catch (e) {
    uiLog("Build failed: " + (e && e.message || e));
    figma.ui.postMessage({
      type: "ack",
      payload: { spec_id: spec.spec_id, error: String(e && e.message || e) },
    });
  }
};
