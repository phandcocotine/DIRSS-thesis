import { useEffect, useState } from "react";
import { useParams } from "react-router-dom";

import {
  exportSessionReport,
  generateSessionAiSummary,
  fetchProtectedRecording,
  getSessionDetail,
  getSessionAiSummary,
  getSessionEvents,
  getSessionReplayWindow,
  getSessionReports,
  getSessionTranscriptionStatus,
} from "../api/client.js";
import AppShell from "../components/layout/AppShell.jsx";
import { getNeutralFacialMovementLabel } from "../utils/facialMovementLabels.js";
import ModelScoreMarker from "../components/ModelScoreMarker.jsx";

export default function PostSessionAnalyticsPage() {
  const { sessionId } = useParams();
  const [sessionDetail, setSessionDetail] = useState(null);
  const [events, setEvents] = useState([]);
  const [reports, setReports] = useState([]);
  const [isLoading, setIsLoading] = useState(true);
  const [errorMessage, setErrorMessage] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [actionError, setActionError] = useState("");
  const [replayWindow, setReplayWindow] = useState(null);
  const [protectedVideoUrl, setProtectedVideoUrl] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    let objectUrl = "";
    setProtectedVideoUrl("");
    if (replayWindow?.video_url) {
      fetchProtectedRecording(replayWindow.video_url, controller.signal)
        .then((blob) => {
          if (controller.signal.aborted) return;
          objectUrl = URL.createObjectURL(blob);
          setProtectedVideoUrl(objectUrl);
        })
        .catch((error) => {
          if (!controller.signal.aborted) setActionError(error.message);
        });
    }
    return () => {
      controller.abort();
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [replayWindow]);
  const [selectedReplayEvent, setSelectedReplayEvent] = useState(null);
  const [isReplayReady, setIsReplayReady] = useState(false);
  const [replayTime, setReplayTime] = useState(0);
  const [showReplayAnnotations, setShowReplayAnnotations] = useState(true);
  const [selectedFusionEventId, setSelectedFusionEventId] = useState("");
  const [replayLoadingEventId, setReplayLoadingEventId] = useState("");
  const [isExportingReport, setIsExportingReport] = useState(false);
  const [aiSummary, setAiSummary] = useState(null);
  const [isGeneratingAiSummary, setIsGeneratingAiSummary] = useState(false);
  const [isCheckingAiSummary, setIsCheckingAiSummary] = useState(true);
  const [analysisPollVersion, setAnalysisPollVersion] = useState(0);
  const [transcriptionStatus, setTranscriptionStatus] = useState({
    // Historical sessions predate the live transcription queue.  They must
    // remain exportable even when there is no queue status to retrieve.
    status: "unavailable",
    is_processing: false,
    report_ready: true,
    pending_segment_count: 0,
    completed_turn_count: 0,
    message: "Checking transcript status...",
  });

  function loadSessionData() {
    setIsLoading(true);
    return Promise.all([
      getSessionDetail(sessionId),
      getSessionEvents(sessionId),
      getSessionReports(sessionId),
    ])
      .then(([detailResponse, eventResponse, reportResponse]) => {
        setSessionDetail(detailResponse);
        setEvents(eventResponse);
        setReports(reportResponse);
        setErrorMessage("");
      })
      .catch((error) => {
        setErrorMessage(error.message);
      })
      .finally(() => {
        setIsLoading(false);
      });
  }

  useEffect(() => {
    loadSessionData();
    setIsCheckingAiSummary(true);
    setAiSummary(null);
    setIsGeneratingAiSummary(false);
  }, [sessionId]);

  useEffect(() => {
    let active = true;
    let timer;
    async function refreshAnalysis() {
      try {
        const result = await getSessionAiSummary(sessionId);
        if (!active) return;
        setAiSummary(result.analysis);
        setIsGeneratingAiSummary(result.status === "processing");
        if (result.status === "processing") {
          timer = window.setTimeout(refreshAnalysis, 2000);
        } else if (result.status === "failed") {
          setActionError("Session analysis could not be saved. You can try again.");
        }
        setIsCheckingAiSummary(false);
      } catch (error) {
        if (!active) return;
        setActionError(error.message);
        setIsCheckingAiSummary(false);
        setIsGeneratingAiSummary(false);
      }
    }
    refreshAnalysis();
    return () => {
      active = false;
      window.clearTimeout(timer);
    };
  }, [sessionId, analysisPollVersion]);

  useEffect(() => {
    let active = true;
    let pollTimer;

    const loadTranscriptionStatus = () => {
      getSessionTranscriptionStatus(sessionId)
        .then((status) => {
          if (!active) return;
          setTranscriptionStatus(status);
          if (status.is_processing) {
            pollTimer = window.setTimeout(loadTranscriptionStatus, 2000);
          }
        })
        .catch(() => {
          if (!active) return;
          setTranscriptionStatus({
            status: "unknown",
            is_processing: false,
            // A status lookup problem must not prevent exporting an existing
            // report. The backend still rejects a genuinely active queue.
            report_ready: true,
            pending_segment_count: 0,
            completed_turn_count: 0,
            message: "Transcript status could not be confirmed. Please retry shortly.",
          });
        });
    };

    loadTranscriptionStatus();
    return () => {
      active = false;
      window.clearTimeout(pollTimer);
    };
  }, [sessionId]);

  function handleViewReplay(eventItem) {
    const timestamp = getEventTime(eventItem);
    setReplayLoadingEventId(eventItem.event_id);
    setActionMessage("");
    setActionError("");

    getSessionReplayWindow(sessionId, timestamp)
      .then((replayResponse) => {
        setIsReplayReady(false);
        setReplayTime(replayResponse.start_time ?? 0);
        setSelectedReplayEvent(eventItem);
        setReplayWindow(replayResponse);
      })
      .catch((error) => {
        setActionError(error.message);
      })
      .finally(() => {
        setReplayLoadingEventId("");
      });
  }

  function handleReportExportClick() {
    if (isGeneratingAiSummary) {
      setActionError("Wait for session analysis to finish before generating the report.");
      return;
    }
    if (transcriptionStatus.is_processing) {
      setActionError("Wait for the transcript status to be ready before generating the report.");
      return;
    }

    setIsExportingReport(true);
    setActionMessage("");
    setActionError("");

    exportSessionReport(sessionId)
      .then((reportBlob) => {
        const downloadUrl = window.URL.createObjectURL(reportBlob);
        const link = document.createElement("a");
        link.href = downloadUrl;
        link.download = reportFilename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        window.URL.revokeObjectURL(downloadUrl);
        setActionMessage("Report export generated.");
      })
      .catch((error) => {
        setActionError(error.message);
      })
      .finally(() => {
        setIsExportingReport(false);
      });
  }

  function handleAiSummaryClick() {
    setIsGeneratingAiSummary(true);
    setActionMessage("");
    setActionError("");

    generateSessionAiSummary(sessionId)
      .then((result) => {
        setAiSummary(result.analysis);
        setIsGeneratingAiSummary(result.status === "processing");
        if (result.status === "processing") setAnalysisPollVersion((version) => version + 1);
      })
      .catch((error) => {
        setActionError(error.message);
        setIsGeneratingAiSummary(false);
      });
  }

  function getEventTime(event) {
    return Number(
      event.timestamp ??
        event.review_start_time ??
        event.timestamp_start ??
        event.timestampStart ??
        0,
    );
  }

  function getEventConfidence(event) {
    return Number(event.confidence ?? 0);
  }

  function getEventEndTime(event) {
    return Number(
      event.review_end_time ??
        event.timestamp_end ??
        event.timestampEnd ??
        getEventTime(event),
    );
  }

  function getEventLabel(event) {
    return getNeutralFacialMovementLabel(
      event.user_facing_label ??
      event.label ??
      event.final_live_label ??
      "Response pattern event"
    );
  }

  const latestReport = reports[0];
  const annotations = [
    ...(sessionDetail?.question_markers ?? []).map((marker) => ({
      event_id: `question-${marker.marker_id}`,
      timestamp: Number(marker.timestamp),
      kind: "Question",
      label: marker.question_text || marker.description || "Question marker",
      tag: marker.tag,
    })),
    ...(sessionDetail?.notes ?? []).map((note) => ({
      event_id: `note-${note.note_id}`,
      timestamp: Number(note.timestamp),
      kind: "Note",
      label: note.note_text,
    })),
  ].sort((a, b) => a.timestamp - b.timestamp);
  // Clip clocks begin at zero; full-recording clocks are already session-relative.
  function updateReplayTime(video) {
    setReplayTime(video.currentTime + (replayWindow?.is_full_recording ? 0 : Number(replayWindow?.start_time ?? 0)));
  }
  const visibleAnnotations = annotations.filter((item) => replayTime >= item.timestamp && replayTime < item.timestamp + 6);
  const caseId = sessionDetail?.case_id ?? "case";
  const reportFilename = `${caseId}-${sessionId}-report.pdf`;
  const sessionDurationEstimate = latestReport?.session_duration_estimate ?? Math.max(
    0,
    ...events.map((event) => getEventEndTime(event) || 0),
  );

  function getEventSourceGroup(event) {
    const source = String(event.source ?? "").toLowerCase();
    const eventType = String(event.event_type ?? "").toLowerCase();

    if (
      eventType.includes("fused") ||
      eventType.includes("fusion") ||
      eventType === "correlated_behavioral_response" ||
      source.includes("fusion") ||
      source.includes("fused")
    ) {
      return "fusion";
    }
    if (
      eventType.includes("vocal") ||
      eventType.includes("audio") ||
      source.includes("audio") ||
      source.includes("vocal")
    ) {
      return "vocal";
    }
    if (
      eventType.includes("facial") ||
      eventType.includes("behavioral_signal") ||
      source.includes("facial")
    ) {
      return "facial";
    }
    return source;
  }

  const chartSourceEvents = events.flatMap((event) => [
    event,
    ...(event.related_child_events ?? []),
  ]);
  function nearbyAnnotationEvents(annotation) {
    return [...new Map(chartSourceEvents.map((event) => [event.event_id, event])).values()]
      .filter((event) => ["facial", "vocal", "fusion"].includes(getEventSourceGroup(event)) && Math.abs(getEventTime(event) - annotation.timestamp) <= 10)
      .sort((a, b) => getEventTime(a) - getEventTime(b));
  }
  const facialEvents = chartSourceEvents
    .filter((event) => getEventSourceGroup(event) === "facial")
    .sort((first, second) => getEventTime(first) - getEventTime(second));
  const vocalEvents = chartSourceEvents
    .filter((event) => getEventSourceGroup(event) === "vocal")
    .sort((first, second) => getEventTime(first) - getEventTime(second));
  const derivedFusionEvents = facialEvents.flatMap((facialEvent, facialIndex) =>
    vocalEvents
      .filter((vocalEvent) => Math.abs(getEventTime(facialEvent) - getEventTime(vocalEvent)) <= 2)
      .map((vocalEvent, vocalIndex) => {
        const timestamp = Number(
          ((getEventTime(facialEvent) + getEventTime(vocalEvent)) / 2).toFixed(2),
        );
        return {
          event_id: `derived-fusion-${facialIndex}-${vocalIndex}-${timestamp}`,
          timestamp,
          review_start_time: Math.max(0, timestamp - 2),
          review_end_time: timestamp + 2,
          user_facing_label: "Synchronized facial-vocal response pattern",
          confidence: Number(
            ((getEventConfidence(facialEvent) + getEventConfidence(vocalEvent)) / 2).toFixed(2),
          ),
          source: "derived_post_session_fusion",
          event_type: "derived_fused_response_marker",
        };
      }),
  );
  const storedFusionEvents = events.filter((event) => getEventSourceGroup(event) === "fusion");
  const fusionEvents = storedFusionEvents.length > 0 ? storedFusionEvents : derivedFusionEvents;
  const selectedFusionEvent = fusionEvents.find(
    (event) => event.event_id === selectedFusionEventId,
  );
  const countSourceEvents = [
    ...events,
    ...(storedFusionEvents.length > 0 ? [] : derivedFusionEvents),
  ];
  const sourceCounts = countSourceEvents.reduce(
    (counts, event) => ({
      ...counts,
      [getEventSourceGroup(event)]: (counts[getEventSourceGroup(event)] ?? 0) + 1,
    }),
    {},
  );
  const chartEvents = [
    ...chartSourceEvents,
    ...(storedFusionEvents.length > 0 ? [] : derivedFusionEvents),
  ]
    .map((event) => ({
      source: getEventSourceGroup(event),
      time: getEventTime(event),
      confidence: getEventConfidence(event),
      scores: event.class_scores ?? [],
    }))
    .filter((event) => ["fusion", "facial", "vocal"].includes(event.source));
  const maxChartTime = Math.max(60, ...chartEvents.map((event) => event.time));

  const chartOrigin = { x: 50, y: 300 };
  const chartSize = { width: 640, height: 250 };

  function getChartPoint(event) {
    const x = chartOrigin.x + (event.time / maxChartTime) * chartSize.width;
    const y =
      chartOrigin.y -
      Math.min(1, Math.max(0, event.confidence)) * chartSize.height;
    return { x, y };
  }

  function getChartSeries(source) {
    const sourceEvents = chartEvents
      .filter((event) => event.source === source)
      .sort((first, second) => first.time - second.time);
    return [
      {
        source,
        time: 0,
        confidence: 0,
        isOrigin: true,
      },
      ...sourceEvents,
    ];
  }

  function getChartPoints(source) {
    const points = getChartSeries(source).map(getChartPoint);
    return points.map((point) => `${point.x},${point.y}`).join(" ");
  }

  function renderChartDots(source, className) {
    return getChartSeries(source).map((event, index) => {
      const point = getChartPoint(event);
      return (
        <ModelScoreMarker
          as="circle"
          scores={event.scores}
          kind={event.isOrigin ? "origin" : source}
          label={event.isOrigin ? "Chart origin" : `${source === "vocal" ? "Vocal" : source} marker at ${event.time}s`}
          className={className}
          cx={point.x}
          cy={point.y}
          key={`${source}-${event.time}-${event.confidence}-${index}`}
          r="4"
        />
      );
    });
  }

  const gridConfidenceLines = [0.25, 0.5, 0.75, 1];
  const gridTimeLines = [0.25, 0.5, 0.75, 1];

  function getReplayVideoSource() {
    if (!replayWindow?.video_url) {
      return "";
    }
    return protectedVideoUrl;
  }

  return (
    <AppShell>
      <div className="post-session-page">
        <h1 className="page-title post-session-title">POST-SESSION ANALYTICS</h1>
        <p className="case-id-pill">{caseId}</p>

        {isLoading && <p>Loading session data...</p>}
        {errorMessage && <p role="alert">Could not load session data: {errorMessage}</p>}
        {actionMessage && <p>{actionMessage}</p>}
        {actionError && <p role="alert">Could not complete action: {actionError}</p>}

        <section className="figma-card post-event-replay">
          <h2>EVENT REPLAY</h2>
          <label className="fusion-select-row">
            SELECT REVIEW SEGMENT
            <select
              value={selectedFusionEventId}
              onChange={(event) => setSelectedFusionEventId(event.target.value)}
            >
              <option value="">Select segment for review</option>
              {fusionEvents.map((event) => (
                <option key={event.event_id} value={event.event_id}>
                  {getEventTime(event)}s - {getEventLabel(event)}
                </option>
              ))}
            </select>
          </label>
          <div className="post-replay-actions">
            <button
              className="figma-button"
              type="button"
              disabled={!selectedFusionEvent || replayLoadingEventId === selectedFusionEventId}
              onClick={() => handleViewReplay(selectedFusionEvent)}
            >
              {replayLoadingEventId === selectedFusionEventId ? "Loading..." : "View Replay"}
            </button>
          </div>
          <div className="post-replay-body">
            <div className="post-video-panel" aria-label="Replay preview area">
              <div className="replay-preview-card">
                <span className="replay-preview-tag">Replay Segment</span>
                <strong>Select a review segment</strong>
                <p>Use the replay control to open the recorded review window.</p>
              </div>
            </div>
            <div className="post-fusion-list">
              {fusionEvents.map((event) => (
                <div className="post-fusion-row" key={event.event_id}>
                  <span>
                    {getEventTime(event)}s - {getEventLabel(event)}
                  </span>
                  <button
                    className="figma-button"
                    type="button"
                    disabled={replayLoadingEventId === event.event_id}
                    onClick={() => handleViewReplay(event)}
                  >
                    {replayLoadingEventId === event.event_id ? "Loading..." : "View Replay"}
                  </button>
                </div>
              ))}
              {fusionEvents.length === 0 && (
                <p>No synchronized review segments are available yet.</p>
              )}
            </div>
          </div>
        </section>

        <section className="figma-card post-annotation-card">
          <h2>QUESTIONS AND NOTES</h2>
          {annotations.length === 0 && <p>No questions or notes were saved for this session.</p>}
          <div className="post-annotation-list">
            {annotations.map((item) => (
              <article className="post-annotation-row" key={item.event_id}>
                <div>
                  <strong>{item.kind} · {item.timestamp.toFixed(1)}s{item.tag ? ` · ${item.tag}` : ""}</strong>
                  <p>{item.label}</p>
                  <details className="annotation-nearby-events">
                    <summary>{nearbyAnnotationEvents(item).length} nearby detected events · within 10 seconds</summary>
                    {nearbyAnnotationEvents(item).length === 0 && <p>No nearby detections were stored. The saved text remains available for review.</p>}
                    {nearbyAnnotationEvents(item).map((event) => (
                      <button key={event.event_id} className="annotation-event-link" type="button" disabled={Boolean(replayLoadingEventId)} onClick={() => handleViewReplay(event)}>
                        {getEventSourceGroup(event) === "fusion" ? "Correlated" : getEventSourceGroup(event)} · {getEventTime(event).toFixed(1)}s · {Math.abs(getEventTime(event) - item.timestamp).toFixed(1)}s {getEventTime(event) < item.timestamp ? "before" : getEventTime(event) > item.timestamp ? "after" : "from"} annotation
                      </button>
                    ))}
                  </details>
                </div>
                <button className="figma-button" type="button" disabled={Boolean(replayLoadingEventId)} onClick={() => handleViewReplay(item)}>
                  {replayLoadingEventId === item.event_id ? "Loading..." : "Replay this moment"}
                </button>
              </article>
            ))}
          </div>
        </section>

        <section className="figma-card post-analytics-card">
          <h2>ANALYTICS</h2>
          <div className="post-analytics-grid">
            <div className="post-line-chart-panel">
              <svg
                className="post-line-chart"
                viewBox="0 0 749 347"
                role="img"
                aria-label="Event confidence by time"
              >
                <rect className="chart-plot-bg" x="50" y="50" width="640" height="250" />
                <g className="chart-grid">
                  {gridConfidenceLines.map((confidence) => {
                    const y = chartOrigin.y - confidence * chartSize.height;
                    return (
                      <line
                        key={`confidence-${confidence}`}
                        x1={chartOrigin.x}
                        x2={chartOrigin.x + chartSize.width}
                        y1={y}
                        y2={y}
                      />
                    );
                  })}
                  {gridTimeLines.map((timeRatio) => {
                    const x = chartOrigin.x + timeRatio * chartSize.width;
                    return (
                      <line
                        key={`time-${timeRatio}`}
                        x1={x}
                        x2={x}
                        y1={chartOrigin.y - chartSize.height}
                        y2={chartOrigin.y}
                      />
                    );
                  })}
                </g>
                <line className="chart-axis" x1="50" y1="300" x2="700" y2="300" />
                <line className="chart-axis" x1="50" y1="50" x2="50" y2="300" />
                <text className="chart-label" x="30" y="304">0</text>
                <text className="chart-label" x="20" y="242">0.25</text>
                <text className="chart-label" x="20" y="179">0.50</text>
                <text className="chart-label" x="20" y="117">0.75</text>
                <text className="chart-label" x="30" y="54">1</text>
                <text className="chart-label" x="44" y="326">0s</text>
                <text className="chart-label" x="620" y="326">{Math.round(maxChartTime)}s</text>
                <text className="chart-label chart-axis-title" x="670" y="326">time</text>
                <text className="chart-label chart-axis-title" x="56" y="42">confidence</text>
                <polyline
                  className="chart-line chart-line-fusion"
                  fill="none"
                  pathLength="1"
                  points={getChartPoints("fusion")}
                />
                <polyline
                  className="chart-line chart-line-facial"
                  fill="none"
                  pathLength="1"
                  points={getChartPoints("facial")}
                />
                <polyline
                  className="chart-line chart-line-vocal"
                  fill="none"
                  pathLength="1"
                  points={getChartPoints("vocal")}
                />
                {renderChartDots("fusion", "chart-dot-fusion")}
                {renderChartDots("facial", "chart-dot-facial")}
                {renderChartDots("vocal", "chart-dot-vocal")}
              </svg>
            </div>
            <div className="post-analytics-side">
              <div className="post-chart-guide">
                <span><i className="legend-swatch marker-audio" /> VOCAL RESPONSE</span>
                <span><i className="legend-swatch marker-facial" /> FACIAL RESPONSE</span>
                <span><i className="legend-swatch marker-fusion" /> SYNCHRONIZED RESPONSE</span>
              </div>
              <section className="post-summary-panel">
                <h3>ANALYTICS SUMMARY</h3>
                <p>Session: {sessionDetail?.session_title ?? sessionId}</p>
                <p>Estimated session duration: {sessionDurationEstimate}s</p>
                <p>Total events: {events.length}</p>
                <p>Synchronized response events: {sourceCounts.fusion ?? 0}</p>
                <p>Facial response events: {sourceCounts.facial ?? 0}</p>
                <p>Vocal response events: {sourceCounts.vocal ?? 0}</p>
              </section>
            </div>
          </div>
        </section>

        <section className="figma-card post-ai-card">
          <h2>SESSION ANALYSIS</h2>
          {aiSummary ? (
            <>
              {Array.isArray(aiSummary.sections) ? (
                <div className="ai-analysis-sections">
                  {aiSummary.sections.map((section) => (
                    <section className="ai-analysis-section" key={section.key ?? section.title}>
                      <h3>{section.title}</h3>
                      <p>{section.text}</p>
                    </section>
                  ))}
                </div>
              ) : (
                <p>{aiSummary.summary_text}</p>
              )}
              <p className="ai-summary-source">
                Source: {aiSummary.source}; method: {aiSummary.model}
              </p>
            </>
          ) : (
            <p>
              Generate neutral review-support analysis based on stored response
              pattern events.
            </p>
          )}
          {(!aiSummary || aiSummary.source === "cached_report_rule_based_fallback") && <button
            className="figma-button"
            type="button"
            disabled={isCheckingAiSummary || isGeneratingAiSummary}
            onClick={handleAiSummaryClick}
          >
            {isGeneratingAiSummary ? "GENERATING..." : isCheckingAiSummary ? "CHECKING..." : "GENERATE ANALYSIS"}
          </button>}
        </section>

        <section className="post-export-row">
          <div>
            <div className="report-filename">Filename: {reportFilename}</div>
            <div className={`transcript-report-status ${transcriptionStatus.status}`}>
              <span
                className={
                  transcriptionStatus.status === "ready"
                    ? "status-dot ready"
                    : "status-dot not-ready"
                }
              />
              <div>
                <strong>
                  {transcriptionStatus.status === "processing"
                    ? "Transcript in progress"
                    : transcriptionStatus.status === "ready"
                      ? "Transcript ready"
                      : "Transcript status"}
                </strong>
                <small>
                  {transcriptionStatus.message}
                  {transcriptionStatus.status === "processing" &&
                  transcriptionStatus.pending_segment_count > 0
                    ? ` ${transcriptionStatus.pending_segment_count} speech segment${transcriptionStatus.pending_segment_count === 1 ? "" : "s"} remaining.`
                    : ""}
                </small>
              </div>
            </div>
          </div>
          <button
            className="figma-button danger post-report-button"
            type="button"
            disabled={
              isExportingReport ||
              isGeneratingAiSummary ||
              transcriptionStatus.is_processing
            }
            onClick={handleReportExportClick}
          >
            {isExportingReport
              ? "GENERATING..."
              : isGeneratingAiSummary
                ? "WAITING FOR ANALYSIS..."
                : transcriptionStatus.status === "processing"
                  ? "TRANSCRIBING..."
                  : transcriptionStatus.status === "loading"
                    ? "CHECKING TRANSCRIPT..."
                : "GENERATE REPORT"}
          </button>
        </section>

        {replayWindow && (
          <div className="modal-backdrop" role="presentation">
            <section className="modal-panel figma-modal" role="dialog" aria-modal="true" aria-labelledby="replay-title">
              <h2 id="replay-title">Event Replay</h2>
              <div className="replay-modal-body">
                <p>Timestamp: {replayWindow.timestamp}s</p>
                <p>
                  Playback window: {replayWindow.start_time}s to{" "}
                  {replayWindow.end_time}s
                </p>
                <p>{selectedReplayEvent ? getEventLabel(selectedReplayEvent) : ""}</p>
                <p>{replayWindow.message}</p>
                {replayWindow.video_available ? (
                  <>
                  <label><input type="checkbox" checked={showReplayAnnotations} onChange={(event) => setShowReplayAnnotations(event.target.checked)} /> Show saved questions and notes</label>
                  <div className="replay-player">
                    {!isReplayReady && (
                      <div className="replay-loading-panel">
                        Preparing replay window...
                      </div>
                    )}
                    <video
                      autoPlay
                      className={isReplayReady ? "replay-video-ready" : "replay-video-loading"}
                      controls
                      onTimeUpdate={(event) => updateReplayTime(event.currentTarget)}
                      onSeeked={(event) => updateReplayTime(event.currentTarget)}
                      key={getReplayVideoSource()}
                      onLoadedData={(event) => {
                        if (!isReplayReady) {
                          setIsReplayReady(true);
                          event.currentTarget.play().catch(() => {
                            // Browser may require the user to press play.
                          });
                        }
                      }}
                      onLoadedMetadata={(event) => {
                        if (replayWindow.is_full_recording) {
                          event.currentTarget.currentTime = replayWindow.start_time ?? 0;
                        }
                        updateReplayTime(event.currentTarget);
                      }}
                      playsInline
                      preload="metadata"
                      src={getReplayVideoSource()}
                    />
                    {isReplayReady && showReplayAnnotations && visibleAnnotations.length > 0 && (
                      <div className="replay-annotation-overlay" aria-label="Saved questions and notes at this moment">
                        {visibleAnnotations.map((item) => (
                          <div key={item.event_id}>
                            <strong>{item.kind} · {item.timestamp.toFixed(1)}s</strong>
                            <p>{item.label}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                  </>
                ) : (
                  <p>
                    No stored session recording is available for this replay window.
                    The event can still be reviewed through the timeline and notes.
                  </p>
                )}
              </div>
              <div className="modal-actions">
                <button
                  className="figma-button"
                  type="button"
                  onClick={() => {
                    setReplayWindow(null);
                    setSelectedReplayEvent(null);
                    setIsReplayReady(false);
                  }}
                >
                  Close
                </button>
              </div>
            </section>
          </div>
        )}
      </div>
    </AppShell>
  );
}
