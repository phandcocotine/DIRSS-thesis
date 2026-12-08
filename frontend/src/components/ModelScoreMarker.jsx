import { useEffect, useId, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { getNeutralFacialMovementLabel } from "../utils/facialMovementLabels.js";

const AUDIO_LABELS = {
  ANG: "Angry", DIS: "Disgust", FEA: "Fear", HAP: "Happy", NEU: "Neutral", SAD: "Sad",
};

export default function ModelScoreMarker({ as: Tag = "button", scores = [], label, kind, children, ...props }) {
  const [position, setPosition] = useState(null);
  const id = useId();
  const closeTimer = useRef(null);
  const triggerRef = useRef(null);
  const popupRef = useRef(null);
  const available = scores.filter((score) => Number.isFinite(score.probability)
    && score.probability >= 0 && score.probability <= 1);
  const isModelEvent = ["audio", "vocal", "facial"].includes(kind);
  const displayScoreLabel = (scoreLabel) => (
    kind === "facial"
      ? getNeutralFacialMovementLabel(scoreLabel)
      : AUDIO_LABELS[scoreLabel] || scoreLabel
  );

  function open(event) {
    clearTimeout(closeTimer.current);
    const rect = event.currentTarget.getBoundingClientRect();
    const width = Math.min(340, window.innerWidth - 24);
    setPosition({
      left: Math.max(12, Math.min(rect.left, window.innerWidth - width - 12)),
      top: rect.bottom < window.innerHeight / 2 ? rect.bottom + 8 : undefined,
      bottom: rect.bottom < window.innerHeight / 2 ? undefined : window.innerHeight - rect.top + 8,
      width,
    });
  }
  function closeSoon() {
    closeTimer.current = setTimeout(() => setPosition(null), 160);
  }
  useEffect(() => {
    const dismiss = () => setPosition(null);
    const onKey = (event) => { if (event.key === "Escape") dismiss(); };
    const onOutside = (event) => {
      if (!triggerRef.current?.contains(event.target) && !popupRef.current?.contains(event.target)) dismiss();
    };
    const onScroll = (event) => {
      if (!popupRef.current?.contains(event.target)) dismiss();
    };
    window.addEventListener("resize", dismiss);
    window.addEventListener("keydown", onKey);
    document.addEventListener("pointerdown", onOutside);
    document.addEventListener("scroll", onScroll, true);
    return () => {
      clearTimeout(closeTimer.current);
      window.removeEventListener("resize", dismiss);
      window.removeEventListener("keydown", onKey);
      document.removeEventListener("pointerdown", onOutside);
      document.removeEventListener("scroll", onScroll, true);
    };
  }, []);

  return <>
    <Tag ref={triggerRef} {...props} {...(Tag === "button" ? { type: "button" } : { role: "button" })}
      tabIndex={0} aria-label={label} aria-describedby={position ? id : undefined}
      onMouseEnter={open} onMouseLeave={closeSoon} onFocus={open} onBlur={closeSoon}
      onClick={open} onKeyDown={(event) => {
        if (["Enter", " "].includes(event.key)) { event.preventDefault(); open(event); }
      }}>
      {children}
    </Tag>
    {position && createPortal(
      <div ref={popupRef} id={id} role="tooltip" className="model-score-popup" style={position}
        onMouseEnter={() => clearTimeout(closeTimer.current)} onMouseLeave={closeSoon}>
        <strong>{label}</strong>
        {isModelEvent && <>
          <p>{kind === "facial" ? "Facial movement category scores" : "Vocal model training-category scores"}</p>
          {available.length ? available.map((score) => (
            <div className="model-score-row" key={score.label}>
              <div><span>{displayScoreLabel(score.label)}</span><b>{(score.probability * 100).toFixed(1)}%</b></div>
              <meter min="0" max="1" value={score.probability} aria-label={score.label} />
            </div>
          )) : <p>Class scores were not saved for this event.</p>}
          <p className="model-score-caution">Machine-generated classification scores can be wrong. These percentages describe the model's categories, not the probability of a person's emotional state. Review the recording and context; the investigator remains responsible for assessment.</p>
        </>}
        {!isModelEvent && <p>Saved review marker. No emotion probabilities are assigned.</p>}
      </div>, document.body,
    )}
  </>;
}
