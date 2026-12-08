const LEGACY_OBJECTIVE_CLASS_LABELS = {
  "facial movement pattern class 1": "lip-corner movement pattern",
  "facial movement pattern class 2": "brow and eyelid movement pattern",
  "facial movement pattern class 3": "brow-lowering movement pattern",
  "facial movement pattern class 4": "lower-face movement pattern",
  "facial movement pattern class 5": "mixed brow and lower-face movement pattern",
  "facial movement pattern class 6": "lip-tightening movement pattern",
  "facial movement pattern class 7": "mixed facial movement pattern",
};

export function getNeutralFacialMovementLabel(label) {
  const value = String(label ?? "").trim();
  return LEGACY_OBJECTIVE_CLASS_LABELS[value.toLowerCase()] ?? value;
}

