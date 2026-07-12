// TestOps Design Agent — Figma plugin (main / sandbox side).
//
// Split:
//   ui.html      — has network access; polls the local bridge and relays
//                  specs to this file via parent.postMessage.
//   code.ts (this file) — runs in the Figma plugin sandbox; has the
//                  `figma` API to actually create nodes.
//
// Build: tsc code.ts  (outputs code.js). Or paste this file's .ts into
// a Figma plugin project created via "Plugins → Development → New plugin…"
// and Figma's tooling will compile it.

/// <reference types="@figma/plugin-typings" />

figma.showUI(__html__, { width: 360, height: 260 });

// --- Types (structural — matches Python schemas.DesignNode) -----------------

interface SpecNode {
  type: "FRAME" | "TEXT" | "RECT" | "IMAGE_PLACEHOLDER" | "COMPONENT_REF";
  name?: string;
  width?: number;
  height?: number;
  x?: number;
  y?: number;
  layout?: "VERTICAL" | "HORIZONTAL" | "NONE";
  padding?: number;
  gap?: number;
  fill?: string;
  stroke?: string;
  cornerRadius?: number;
  text?: string;
  fontSize?: number;
  fontWeight?: number;
  fontFamily?: string;
  textColor?: string;
  componentName?: string;
  children?: SpecNode[];
}

interface DesignSpec {
  spec_id: string;
  ticket_id: string;
  title: string;
  description?: string;
  canvas: SpecNode;
  notes?: string[];
}

// --- Utilities --------------------------------------------------------------

function hexToRGB(hex: string): RGB {
  const h = hex.replace("#", "");
  const n = h.length === 3
    ? h.split("").map((c) => c + c).join("")
    : h.padEnd(6, "0").slice(0, 6);
  const r = parseInt(n.slice(0, 2), 16) / 255;
  const g = parseInt(n.slice(2, 4), 16) / 255;
  const b = parseInt(n.slice(4, 6), 16) / 255;
  return { r, g, b };
}

function solid(hex: string): SolidPaint {
  return { type: "SOLID", color: hexToRGB(hex) };
}

function uiLog(text: string) {
  figma.ui.postMessage({ type: "log", text });
}

// Pre-load a safe default font so TEXT nodes never fail.
async function ensureFont(family: string, style: string = "Regular"): Promise<FontName> {
  try {
    await figma.loadFontAsync({ family, style });
    return { family, style };
  } catch {
    await figma.loadFontAsync({ family: "Inter", style: "Regular" });
    return { family: "Inter", style: "Regular" };
  }
}

// --- Node builders ----------------------------------------------------------

async function buildNode(spec: SpecNode): Promise<SceneNode | null> {
  switch (spec.type) {
    case "FRAME":                return await buildFrame(spec);
    case "TEXT":                 return await buildText(spec);
    case "RECT":                 return buildRect(spec);
    case "IMAGE_PLACEHOLDER":    return buildPlaceholder(spec);
    case "COMPONENT_REF":        return buildComponentRef(spec);
    default:
      uiLog("Unknown node type: " + (spec as any).type);
      return null;
  }
}

async function buildFrame(spec: SpecNode): Promise<FrameNode> {
  const frame = figma.createFrame();
  frame.name = spec.name || "Frame";
  if (spec.width && spec.height) frame.resize(spec.width, spec.height);
  if (spec.fill) frame.fills = [solid(spec.fill)];
  if (spec.stroke) frame.strokes = [solid(spec.stroke)];
  if (spec.cornerRadius != null) frame.cornerRadius = spec.cornerRadius;

  if (spec.layout && spec.layout !== "NONE") {
    frame.layoutMode = spec.layout;
    const pad = spec.padding ?? 16;
    frame.paddingLeft = pad; frame.paddingRight = pad;
    frame.paddingTop = pad;  frame.paddingBottom = pad;
    frame.itemSpacing = spec.gap ?? 8;
    frame.primaryAxisSizingMode = "AUTO";
    frame.counterAxisSizingMode = "AUTO";
  }

  for (const child of spec.children || []) {
    const node = await buildNode(child);
    if (node) frame.appendChild(node);
  }
  return frame;
}

async function buildText(spec: SpecNode): Promise<TextNode> {
  const family = spec.fontFamily || "Inter";
  const weight = spec.fontWeight ?? 400;
  const style = weight >= 700 ? "Bold" : weight >= 500 ? "Medium" : "Regular";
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

function buildRect(spec: SpecNode): RectangleNode {
  const r = figma.createRectangle();
  r.name = spec.name || "Rect";
  r.resize(spec.width || 100, spec.height || 40);
  if (spec.fill) r.fills = [solid(spec.fill)];
  else r.fills = [solid("#E5E7EB")];
  if (spec.stroke) r.strokes = [solid(spec.stroke)];
  if (spec.cornerRadius != null) r.cornerRadius = spec.cornerRadius;
  return r;
}

function buildPlaceholder(spec: SpecNode): FrameNode {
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

// A COMPONENT_REF is a repo component (Button, Table, CustomAgGrid…).
// We don't have the real component in Figma, so we render a labelled
// placeholder rect. Keeps the design legible and makes it obvious to
// the developer which reusable component to drop in later.
function buildComponentRef(spec: SpecNode): FrameNode {
  const f = figma.createFrame();
  f.name = "⚛ " + (spec.componentName || spec.name || "Component");
  f.resize(spec.width || 160, spec.height || 40);
  f.fills = [solid("#EEF2FF")];
  f.strokes = [solid("#6366F1")];
  f.strokeWeight = 1;
  f.cornerRadius = spec.cornerRadius ?? 6;
  return f;
}

// --- Main message handler ---------------------------------------------------

figma.ui.onmessage = async (msg) => {
  if (msg.type !== "materialise") return;
  const spec = msg.spec as DesignSpec;
  uiLog("Materialising " + spec.spec_id);

  try {
    const root = await buildNode(spec.canvas);
    if (!root) throw new Error("Root node failed to build");
    root.name = `[${spec.ticket_id}] ${spec.title}`;

    // Place to the right of whatever's already on the page.
    const page = figma.currentPage;
    const existing = page.children;
    let maxX = 0;
    for (const c of existing) {
      if (c.id === root.id) continue;
      const right = c.x + (c.width || 0);
      if (right > maxX) maxX = right;
    }
    root.x = maxX + 80;
    root.y = 0;

    figma.currentPage.selection = [root];
    figma.viewport.scrollAndZoomIntoView([root]);

    const fileKey = (figma as any).fileKey || "";
    const nodeId = root.id;
    const encodedNode = encodeURIComponent(nodeId);
    const url = fileKey
      ? `https://www.figma.com/file/${fileKey}?node-id=${encodedNode}`
      : `figma://node?id=${encodedNode}`;  // fallback for local files

    figma.ui.postMessage({
      type: "ack",
      payload: {
        spec_id:   spec.spec_id,
        figma_url: url,
        node_id:   nodeId,
        file_key:  fileKey,
      },
    });
  } catch (e: any) {
    uiLog("Build failed: " + (e && e.message || e));
    figma.ui.postMessage({
      type: "ack",
      payload: { spec_id: spec.spec_id, error: String(e && e.message || e) },
    });
  }
};
