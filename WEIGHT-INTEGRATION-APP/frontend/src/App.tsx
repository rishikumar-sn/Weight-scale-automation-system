import { useCallingNavigation } from "./callNavigation";
import { Icon, IconButton, IconLink, StatusLabel } from "./UiControls";
import type { StatusTone } from "./UiControls";
import { scaleCaptureAction } from "./scaleCapture";
import { CaptureTime, PdfActions, SessionHistory, SessionProgress, SessionResults, requestJson } from "./sessionHistory";
import type { SessionDetail, SessionRow, TareMode } from "./sessionHistory";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ReactNode } from "react";

type Roi = { x: number; y: number; width: number; height: number };
type CaptureTab = "jewellery" | "tare";
type CaptureState = Record<string, any>;

const frontendEntrypoint = import.meta.env.PROD ? new URL(import.meta.url).pathname : null;

const CAPTURE_MODELS = [
  ["foreign_objects", "Anomaly / foreign-object model", "Detect paper, packets, coins, bars, other objects and overlapping jewellery. Coins and bars require manual gold verification. Disabling also bypasses foreground verification and rim filtering, which need this model's masks."],
  ["component_presence", "Foreground verification", "Require anomaly-model jewellery evidence for each foreground region."],
  ["rim_filter", "Tray-rim filter", "Use geometry and jewellery classification to exclude verified tray-edge strips."],
  ["thread_only", "Thread-only / empty-testbed model", "Reject loose thread, tassels and empty-testbed crops."],
  ["real_print", "Real / printed jewellery model", "Reject printed jewellery and uncertain real/print predictions."],
  ["semantic_validation", "Non-jewellery semantic check", "Check raw crops for non-jewellery before type classification. Type classification still runs."],
  ["bangle_placement", "Bangle placement check", "Check bangle opening geometry during classification, confirmation and analysis."],
  ["thread_segmentation", "Thread segmentation model", "Exclude segmented thread pixels from stone analysis on applicable jewellery."],
];

const FLICKER_METHODS = [
  ["driver", "Current shutter / driver", "Keep the station’s existing calibrated camera settings."],
  ["adaptive", "Adaptive shutter", "Set exposure and a short average once when applied, then keep those settings until you apply again. Linux V4L2."],
  ["adaptive_average", "Adaptive filtering", "Check lighting once when applied, then keep raw video or 90-frame averaging until you apply again."],
  ["normal", "Normal · raw", "Use the camera image without software flicker correction."],
  ["driver_50", "Driver · 50 Hz", "Ask the camera driver to compensate for 50 Hz lighting."],
  ["driver_60", "Driver · 60 Hz", "Ask the camera driver to compensate for 60 Hz lighting."],
  ["shutter_100", "Shutter · 1/100 s", "An exact 10 ms exposure for 50 Hz lighting. Linux V4L2."],
  ["shutter_50", "Shutter · 1/50 s", "An exact 20 ms exposure for 50 Hz lighting. Linux V4L2."],
  ["average_30", "Average · 30 frames", "Smooth moving bands over 30 frames. Keep the jewellery still while the filter settles."],
  ["average_90", "Average · 90 frames", "Stronger smoothing over 90 frames. Moving objects may leave trails while the filter settles."],
  ["row", "Row correction", "Reduce horizontal brightness bands. This can also change natural shading."],
  ["hybrid", "Hybrid · average + rows", "Combine 90-frame averaging and horizontal row correction."],
  ["temporal_average", "Legacy temporal filter", "Use the station’s saved averaging and brightness correction configuration."],
];

const COMBINED_NECK_LABEL = "Chain / Necklace";
const NECK_JEWELLERY_NOTE = "This jewellery type may include necklace, haram, kasu mala, dollar chain, mangalsutra, pendant chain, and similar neck jewellery.";
const EAR_NOSE_LABEL = "Earrings / Nosepin";
const EAR_NOSE_NOTE = "Usually earrings; this category may also include a nosepin or nose ornament.";

function ResultImage({ src, alt, label }: { src?: string | null; alt: string; label?: string }) {
  if (!src) return null;
  return (
    <figure className="resultFigure">
      <a href={src} target="_blank" rel="noreferrer" title="Open full-size image" aria-label={`${label || alt}: open full-size image in a new tab`}>
        <img className="resultImage" src={src} alt={alt} />
        <span className="imageZoomHint">View full size</span>
      </a>
      {label && <figcaption>{label}</figcaption>}
    </figure>
  );
}

function CaptureSummary({ identity, assignment, status, statusTone, session, groupStatus, action }: {
  identity: string;
  assignment?: string;
  status: string;
  statusTone?: StatusTone;
  session?: SessionDetail;
  groupStatus?: string;
  action?: ReactNode;
}) {
  const total = session?.declared_piece_count;
  const confirmed = session?.confirmed_individual_count ?? 0;
  return (
    <section className="captureSummary" aria-label="Capture overview">
      <div className="captureSummaryTop">
        <div className="captureIdentity">
          <h2>{identity}</h2>
          {session && <p>Started <CaptureTime value={session.initiated_at} /></p>}
        </div>
        {action}
      </div>
      <dl className="captureStatuses" aria-live="polite">
        {assignment && <div><dt>Loan assignment</dt><dd>{assignment}</dd></div>}
        <div><dt className="srOnly">Capture status</dt><dd><StatusLabel tone={statusTone}>{status}</StatusLabel></dd></div>
      </dl>
      {session && (
        <div className="captureProgress">
          <div>
            <span><strong>{total != null ? `${confirmed} / ${total}` : confirmed}</strong> jewels confirmed</span>
            {groupStatus && <span>{groupStatus}</span>}
          </div>
          {total != null && <progress aria-label="Individual jewels confirmed" value={Math.min(confirmed, total)} max={total} />}
        </div>
      )}
    </section>
  );
}

export default function App() {
  const [live, setLive] = useState<any>({ camera: {}, scale: {} });
  const calling = useCallingNavigation(Boolean(live.live_calls));
  const [settings, setSettings] = useState<any>(null);
  const recordingEnabled = settings?.capture?.record_video ?? true;
  const [recordVideoDraft, setRecordVideoDraft] = useState(true);
  const los = live.los;
  const standalone = los?.enabled === false;
  const losLoanId: string | null = los?.enabled ? (los.los_loan_id ?? los.loan_id) : null;
  const lastUploadedLoanId = los?.last_uploaded_los_loan_id ?? los?.last_uploaded;
  const assignedSessionId: number | null = los?.phase === "capturing" ? los.session_ref : null;
  const assignedTareMode: TareMode | null =
    assignedSessionId !== null && (los?.operation === "pledge" || los?.operation === "release")
      ? los.operation : null;
  const assignedTare = assignedTareMode !== null;
  const activeTareJobId: string | null = assignedTare ? los.job_id : null;
  const [loadedTareJobId, setLoadedTareJobId] = useState<string | null>(null);
  const tareRequest = useRef<AbortController | null>(null);
  const tareCaptureCardRef = useRef<HTMLElement>(null);
  const [hardwarePlatform, setHardwarePlatform] = useState("");
  const [labels, setLabels] = useState<string[]>([]);
  const [active, setActive] = useState<CaptureState | null>(null);
  const [busy, setBusy] = useState(false);
  const [failedCaptureSession, setFailedCaptureSession] = useState<number | null>(null);
  const [capturePending, setCapturePending] = useState(false);
  const [capturePreview, setCapturePreview] = useState<string | null>(null);
  const [shuttingDown, setShuttingDown] = useState(false);
  const [message, setMessage] = useState("Enter a Session ID to begin.");
  const [error, setError] = useState("");
  const [setupOpen, setSetupOpen] = useState(false);
  const [settingsSection, setSettingsSection] = useState<"los" | "flicker" | "areas" | "rotation" | "scale" | "packet" | "stones" | "models" | "recording">("flicker");
  const [flickerMode, setFlickerMode] = useState("driver");
  const [modelDraft, setModelDraft] = useState<Record<string, boolean>>({});
  const [stoneWeightEnabled, setStoneWeightEnabled] = useState(false);
  const [scaleModel, setScaleModel] = useState("embsys_wm");
  const [packetModel, setPacketModel] = useState("embsys");
  const [cameraRotation, setCameraRotation] = useState(-90);
  const [settingsSaving, setSettingsSaving] = useState(false);
  const [settingsNotice, setSettingsNotice] = useState("");
  const [drawingTarget, setDrawingTarget] = useState<"processing" | "apriltag" | "testbed_guide" | null>(null);
  const [draftRois, setDraftRois] = useState<{ processing: Roi | null; apriltag: Roi | null; testbed_guide?: Roi | null }>({ processing: null, apriltag: null });
  const dragRef = useRef<{ x: number; y: number; target: "processing" | "apriltag" | "testbed_guide" } | null>(null);
  const settingsButtonRef = useRef<HTMLButtonElement>(null);
  const closeSettingsRef = useRef<HTMLButtonElement>(null);
  const [rois, setRois] = useState<{ processing: Roi | null; apriltag: Roi | null; testbed_guide?: Roi | null }>({
    processing: null,
    apriltag: null,
  });
  const [itemCorrections, setItemCorrections] = useState<Record<number, string>>({});
  const [captureTab, setCaptureTab] = useState<CaptureTab>("jewellery");
  const [tareMode, setTareMode] = useState<TareMode>("pledge");
  const [session, setSession] = useState<SessionDetail | null>(null);
  const [sessionInput, setSessionInput] = useState("");
  const [finishRequested, setFinishRequested] = useState(false);
  const sessionMutation = useRef(0);
  const [sessionCountInput, setSessionCountInput] = useState("");
  const [tareSession, setTareSession] = useState<SessionRow | null>(null);
  const [tareCapture, setTareCapture] = useState<CaptureState | null>(null);
  const [historyVersion, setHistoryVersion] = useState(0);
  const [currentTime, setCurrentTime] = useState(() => new Date());
  const [videoSrc, setVideoSrc] = useState("/api/video");
  const [cameraReconnecting, setCameraReconnecting] = useState(false);
  const [markerRefreshing, setMarkerRefreshing] = useState(false);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const cameraAreaRef = useRef<HTMLDivElement>(null);
  const cameraImageRef = useRef<HTMLImageElement>(null);
  const shutdownRequestedRef = useRef(false);
  const videoRetryRef = useRef<number | null>(null);
  const cameraWasConnectedRef = useRef(false);
  const markerRefreshAttemptedRef = useRef(false);
  const scaleEventRef = useRef<number | null>(null);
  const scaleCaptureBusyRef = useRef(false);
  const backendRunRef = useRef<string | null>(null);

  useEffect(() => {
    const timer = window.setInterval(() => setCurrentTime(new Date()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const connected = Boolean(live.camera?.connected);
    if (connected && !cameraWasConnectedRef.current) {
      setVideoSrc(`/api/video?reconnect=${Date.now()}`);
    }
    cameraWasConnectedRef.current = connected;
  }, [live.camera?.connected]);

  useEffect(() => () => {
    if (videoRetryRef.current !== null) window.clearTimeout(videoRetryRef.current);
  }, []);

  function retryVideoStream() {
    if (shutdownRequestedRef.current || videoRetryRef.current !== null) return;
    videoRetryRef.current = window.setTimeout(() => {
      videoRetryRef.current = null;
      setVideoSrc(`/api/video?retry=${Date.now()}`);
    }, 2000);
  }

  async function reconnectCamera() {
    if (cameraReconnecting || shutdownRequestedRef.current) return;
    setCameraReconnecting(true);
    setError("");
    setMessage("Reconnecting the camera...");
    setLive((current: any) => ({
      ...current,
      camera: { ...(current.camera || {}), connected: false, status: "Camera reconnecting" },
    }));
    try {
      await requestJson("/api/camera/reconnect", { method: "POST" });
      setVideoSrc(`/api/video?manual-reconnect=${Date.now()}`);
      setMessage("Camera reconnect requested. The live view will return when the camera is available.");
    } catch (reason: any) {
      setError(reason.message);
    } finally {
      setCameraReconnecting(false);
    }
  }

  useEffect(() => {
    requestJson("/api/settings").then((data) => {
      setSettings(data.settings);
      setRecordVideoDraft(data.settings.capture?.record_video ?? true);
      setHardwarePlatform(data.platform);
      setFlickerMode(data.settings.camera.anti_flicker_mode);
      setScaleModel(data.settings.scale.model || "embsys_wm");
      setPacketModel(data.settings.packet_scanner?.model || "embsys");
      setModelDraft(data.settings.models || {});
      setStoneWeightEnabled(data.settings.stone_analysis?.enable_weight_estimation ?? false);
      setCameraRotation(data.settings.camera.rotation % 360 === 90 ? 90 : -90);
      setLabels(data.labels || []);
      setRois(data.settings.rois || { processing: null, apriltag: null });
    }).catch((reason) => setError(reason.message));
  }, []);

  async function refreshMarkerRoi(automatic = false) {
    if (markerRefreshing || shutdownRequestedRef.current) return;
    setMarkerRefreshing(true);
    if (!automatic) {
      setError("");
      setMessage("Detecting the AprilTag and refreshing its area...");
    }
    try {
      const data = await requestJson("/api/settings/rois/apriltag/refresh", { method: "POST" });
      setSettings(data.settings);
      setRois((current) => ({ ...current, apriltag: data.roi }));
      setError("");
      setMessage(automatic ? "Marker area detected automatically." : "Marker area refreshed.");
      return data;
    } catch (reason: any) {
      if (!automatic || !rois.apriltag) setError(reason.message);
      if (!automatic) setMessage("Could not refresh the marker area.");
    } finally {
      setMarkerRefreshing(false);
    }
  }

  useEffect(() => {
    if (!settings || !live.camera?.connected || markerRefreshAttemptedRef.current) return;
    markerRefreshAttemptedRef.current = true;
    void refreshMarkerRoi(true);
  }, [settings, live.camera?.connected]);

  useEffect(() => {
    let disposed = false;
    let socket: WebSocket | null = null;
    let reconnectTimer: number | null = null;
    const protocol = location.protocol === "https:" ? "wss" : "ws";

    const applyLiveState = (payload: any) => {
      if (disposed) return;
      if (frontendEntrypoint && payload.frontend_entrypoint && payload.frontend_entrypoint !== frontendEntrypoint) {
        disposed = true;
        window.location.reload();
        return;
      }
      const restarted = backendRunRef.current !== null && backendRunRef.current !== payload.run_id;
      backendRunRef.current = payload.run_id;
      setLive(payload);
      if (restarted) {
        scaleEventRef.current = null;
        setActive(null);
        setFailedCaptureSession(null);
        setCapturePending(false);
        setCapturePreview(null);
        setItemCorrections({});
        setSession(null);
        setFinishRequested(false);
        setTareSession(null);
        setTareCapture(null);
        setHistoryVersion(version => version + 1);
        setCaptureTab("jewellery");
        setTareMode("pledge");
        setBusy(false);
        setSetupOpen(false);
        setError("");
        setMessage("Enter a Session ID to begin.");
        setVideoSrc(`/api/video?restart=${Date.now()}`);
        return;
      }

    };

    const connectSocket = () => {
      if (disposed || shutdownRequestedRef.current) return;
      socket = new WebSocket(`${protocol}://${location.host}/ws/live`);
      socket.onmessage = (event) => applyLiveState(JSON.parse(event.data));
      socket.onerror = () => socket?.close();
      socket.onclose = () => {
        if (disposed || shutdownRequestedRef.current) return;
        setLive((current: any) => ({
          ...current,
          camera: { ...(current.camera || {}), connected: false },
          scale: { ...(current.scale || {}), connected: false, weight_g: null },
        }));
        reconnectTimer = window.setTimeout(connectSocket, 1000);
      };
    };

    const pollLiveState = () => {
      if (disposed || shutdownRequestedRef.current) return;
      requestJson(`/api/live?poll=${Date.now()}`, { cache: "no-store" })
        .then(applyLiveState)
        .catch(() => setLive((current: any) => ({
          ...current,
          camera: { ...(current.camera || {}), connected: false },
          scale: { ...(current.scale || {}), connected: false, weight_g: null },
        })));
    };

    connectSocket();
    pollLiveState();
    const pollTimer = window.setInterval(pollLiveState, 1000);
    return () => {
      disposed = true;
      window.clearInterval(pollTimer);
      if (reconnectTimer !== null) window.clearTimeout(reconnectTimer);
      socket?.close();
    };
  }, []);

  const videoContentRect = useCallback(() => {
    const area = cameraAreaRef.current;
    const image = cameraImageRef.current;
    if (!area) return null;
    const bounds = area.getBoundingClientRect();
    const sourceWidth = image?.naturalWidth || 0;
    const sourceHeight = image?.naturalHeight || 0;
    if (!sourceWidth || !sourceHeight) {
      return { bounds, left: 0, top: 0, width: bounds.width, height: bounds.height };
    }
    const scale = Math.min(bounds.width / sourceWidth, bounds.height / sourceHeight);
    const width = sourceWidth * scale;
    const height = sourceHeight * scale;
    return {
      bounds,
      left: (bounds.width - width) / 2,
      top: (bounds.height - height) / 2,
      width,
      height,
    };
  }, []);

  const drawRois = useCallback(() => {
    const canvas = canvasRef.current;
    const area = cameraAreaRef.current;
    const video = videoContentRect();
    if (!canvas || !area || !video) return;
    const rect = area.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);
    canvas.style.width = `${rect.width}px`;
    canvas.style.height = `${rect.height}px`;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.scale(dpr, dpr);
    context.clearRect(0, 0, rect.width, rect.height);
    const render = (roi: Roi | null, color: string) => {
      if (!roi) return;
      const x = video.left + roi.x * video.width;
      const y = video.top + roi.y * video.height;
      const width = roi.width * video.width;
      const height = roi.height * video.height;
      context.strokeStyle = color;
      context.lineWidth = 1;
      context.strokeRect(x, y, width, height);
    };
    if (setupOpen && settingsSection === "areas") {
      render(draftRois.testbed_guide ?? null, "#edbc63");
      if (drawingTarget === "apriltag") render(draftRois.apriltag, "#6bc9aa");
      if (drawingTarget === "processing") render(draftRois.processing, "#8cb8ee");
    }
  }, [draftRois, setupOpen, settingsSection, videoContentRect, drawingTarget]);

  useEffect(() => {
    drawRois();
    const observer = new ResizeObserver(drawRois);
    if (cameraAreaRef.current) observer.observe(cameraAreaRef.current);
    window.addEventListener("orientationchange", drawRois);
    return () => {
      observer.disconnect();
      window.removeEventListener("orientationchange", drawRois);
    };
  }, [drawRois, setupOpen]);

  function toggleSettings() {
    if (!setupOpen) {
      setFlickerMode(settings?.camera?.anti_flicker_mode || "driver");
      setCameraRotation(settings?.camera?.rotation % 360 === 90 ? 90 : -90);
      setScaleModel(settings?.scale?.model || "embsys_wm");
      setPacketModel(settings?.packet_scanner?.model || "embsys");
      setModelDraft(settings?.models || {});
      setStoneWeightEnabled(settings?.stone_analysis?.enable_weight_estimation ?? false);
      setDraftRois(rois);
      setSettingsNotice("");
    }
    setDrawingTarget(null);
    dragRef.current = null;
    setSetupOpen(value => !value);
  }

  useEffect(() => {
    if (!setupOpen) return;
    closeSettingsRef.current?.focus();
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setSetupOpen(false);
        setDrawingTarget(null);
        dragRef.current = null;
        settingsButtonRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [setupOpen]);

  async function saveFlicker() {
    setSettingsSaving(true);
    setSettingsNotice("");
    try {
      const data = await requestJson("/api/settings/camera/flicker", { method: "PUT", body: JSON.stringify({ mode: flickerMode }) });
      setSettings(data.settings);
      setSettingsNotice("Saved. The camera is reconnecting with your selected method.");
    } catch (reason: any) { setSettingsNotice(`Could not save: ${reason.message}`); }
    finally { setSettingsSaving(false); }
  }

  async function saveAreas() {
    setSettingsSaving(true);
    try {
      const data = await requestJson("/api/settings/rois", { method: "PUT", body: JSON.stringify(draftRois) });
      setSettings(data);
      setRois(data.rois);
      setDrawingTarget(null);
      setSettingsNotice("Camera areas saved. The guide is optional and appears only in these settings.");
    } catch (reason: any) { setSettingsNotice(`Could not save: ${reason.message}`); }
    finally { setSettingsSaving(false); }
  }

  async function saveScale() {
    if (settingsSaving) return;
    setSettingsSaving(true);
    setSettingsNotice("");
    try {
      const data = await requestJson("/api/settings/scale", { method: "PUT", body: JSON.stringify({ model: scaleModel }) });
      setSettings(data.settings);
      setLive((current: any) => ({ ...current, scale: data.scale }));
      setSettingsNotice("Scale selection saved. Connecting now; it will reconnect automatically after unplugging and on startup.");
    } catch (reason: any) { setSettingsNotice(`Could not apply scale: ${reason.message}`); }
    finally { setSettingsSaving(false); }
  }

  async function savePacketModel() {
    if (settingsSaving) return;
    setSettingsSaving(true);
    setSettingsNotice("");
    try {
      const data = await requestJson("/api/settings/packet-scanner", { method: "PUT", body: JSON.stringify({ model: packetModel }) });
      setSettings(data.settings);
      setSettingsNotice("Packet model applied and saved for the next tare capture.");
    } catch (reason: any) { setSettingsNotice(`Could not apply packet model: ${reason.message}`); }
    finally { setSettingsSaving(false); }
  }

  function checkCaptureUnit() {
    if (live.scale?.model === "accet_cg1003l") {
      if (live.scale?.unit !== "g") {
        setError("Change the weight scale mode to grams (g), then press the scale button again.");
        return false;
      }
      return true;
    }
    if (live.scale?.connected && live.scale?.unit === "ct") {
      window.alert("ct capture is not allowed. Switch the scale to grams (g) and try again.");
      return false;
    }
    return true;
  }

  async function saveRotation() {
    if (settingsSaving) return;
    setSettingsSaving(true);
    setSettingsNotice("");
    try {
      const data = await requestJson("/api/settings/camera/rotation", { method: "PUT", body: JSON.stringify({ rotation: cameraRotation }) });
      setSettings(data.settings);
      setRois(data.settings.rois);
      setDraftRois(data.settings.rois);
      setDrawingTarget(null);
      dragRef.current = null;
      setSettingsNotice("Rotation applied and saved. It will be restored next time you open the app.");
    } catch (reason: any) { setSettingsNotice(`Could not apply rotation: ${reason.message}`); }
    finally { setSettingsSaving(false); }
  }

  function pointerPosition(event: { clientX: number; clientY: number }) {
    const video = videoContentRect();
    if (!video || !video.width || !video.height) return null;
    return { x: Math.max(0, Math.min(1, (event.clientX - video.bounds.left - video.left) / video.width)),
      y: Math.max(0, Math.min(1, (event.clientY - video.bounds.top - video.top) / video.height)) };
  }

  async function shutdownBackend() {
    if (!window.confirm("Shut down the backend safely? The camera and scale will be disconnected.")) return;
    shutdownRequestedRef.current = true;
    setShuttingDown(true);
    setError("");
    setMessage("Safely shutting down the camera, scale, and backend...");
    try {
      await requestJson("/api/shutdown", { method: "POST" });
    } catch (reason: any) {
      shutdownRequestedRef.current = false;
      setShuttingDown(false);
      setError(reason.message);
    }
  }

  function changeTab(tab: CaptureTab) {
    if (tab !== captureTab) void stopRecordingSession();
    setCaptureTab(tab);
    setError("");
    setMessage("");
  }

  async function reviewCapture(captured: CaptureState) {
    if (captured.group_photo) {
      setMessage("Review the group photo and combined weight.");
      return;
    }
    setMessage("Checking your photo...");
    const reviewed = await requestJson(`/api/captures/${captured.id}/item-type`, { method: "POST" });
    setActive(reviewed);
    setItemCorrections(Object.fromEntries(
      (reviewed.classification?.items || []).map((item: any) => [item.index, item.predicted_label]),
    ));
    setMessage(reviewed.status === "rejected" ? reviewed.rejection_reason : "Review the photo and confirm.");
  }

  async function retryReview() {
    if (!active) return;
    setBusy(true);
    setError("");
    try {
      await reviewCapture(active);
    } catch (reason: any) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  async function openSession() {
    setBusy(true);
    setError("");
    try {
      const next: SessionDetail = await requestJson("/api/sessions", {
        method: "POST", body: JSON.stringify({ session_id: sessionInput, declared_piece_count: Number(sessionCountInput) }),
      });
      const pending = next.pending_capture;
      setSession(next);
      setSessionInput("");
      setActive(pending);
      setSessionCountInput("");
      setItemCorrections(Object.fromEntries((pending?.classification?.items || []).map(
        (item: any) => [item.index, item.confirmed_label || item.predicted_label],
      )));
      setMessage(next.jewellery_completed_at ? "Jewellery capture is complete." : "Session open. Continue with jewellery capture.");
      if (pending?.status === "captured") await reviewCapture(pending);
    } catch (reason: any) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  function backToSessions() {
    void stopRecordingSession();
    setFailedCaptureSession(null);
    setFinishRequested(false);
    setSession(null);
    setSessionInput("");
    setActive(null);
    setSessionCountInput("");
    setItemCorrections({});
    setError("");
    setMessage("Enter a Session ID to begin.");
    setHistoryVersion(version => version + 1);
  }

  async function finishSession() {
    if (!session) return;
    if (session.processing_count > 0) {
      setFinishRequested(true);
      return;
    }
    setFinishRequested(false);
    setBusy(true);
    setError("");
    try {
      const finished = await requestJson(`/api/sessions/${session.id}/finish`, { method: "POST" });
      setSession(finished);
      setActive(null);
      setHistoryVersion(version => version + 1);
      setMessage("Jewellery capture is complete.");
    } catch (reason: any) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  async function removeCapture(captureId: string) {
    if (!session || !window.confirm("Remove this capture from the session evidence?")) return;
    setBusy(true);
    setError("");
    try {
      sessionMutation.current += 1;
      const next = await requestJson(`/api/sessions/${session.id}/captures/${captureId}`, { method: "DELETE" });
      sessionMutation.current += 1;
      setSession(next);
      if (active?.id === captureId) startNew();
      setMessage("Capture removed from the session evidence.");
    } catch (reason: any) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  function selectTareMode(mode: TareMode) {
    if (mode === tareMode) return;
    void stopRecordingSession();
    setTareMode(mode);
    setTareSession(null);
    setTareCapture(null);
    setError("");
    setMessage("");
  }

  function showCapturePreview() {
    // Freeze the displayed camera frame immediately, before either API call finishes.
    // The server's saved original replaces this preview once capture preparation returns.
    let preview: string | null = null;
    const image = cameraImageRef.current;
    if (image?.naturalWidth && image.naturalHeight) {
      try {
        const snapshot = document.createElement("canvas");
        snapshot.width = image.naturalWidth;
        snapshot.height = image.naturalHeight;
        const context = snapshot.getContext("2d");
        if (context) {
          context.drawImage(image, 0, 0);
          preview = snapshot.toDataURL("image/jpeg", 0.9);
        }
      } catch {
        // A preview failure must never prevent the actual capture.
      }
    }
    setCapturePreview(preview);
    setCapturePending(true);
  }

  async function stopRecordingSession() {
    const current = live.capture_session;
    if (!current) return;
    try {
      const response = await fetch(`/api/capture-session/${encodeURIComponent(current.id)}`, { method: "DELETE" });
      if (!response.ok) throw new Error("Could not close the recording session.");
      setLive((previous: any) => ({ ...previous, capture_session: null }));
    } catch (reason: any) {
      setError(reason.message);
    }
  }

  async function saveRecordingSettings() {
    setSettingsSaving(true);
    setSettingsNotice("");
    try {
      const data = await requestJson("/api/settings/capture", {
        method: "PUT", body: JSON.stringify({ record_video: recordVideoDraft }),
      });
      setSettings(data.settings);
      setSettingsNotice("Video recording settings saved.");
    } catch (reason: any) {
      setError(reason.message);
    } finally {
      setSettingsSaving(false);
    }
  }

  async function capture(reusePreview = false, readingId?: number, savePreviousCorrections = false) {
    if (!session || session.jewellery_completed_at || finishRequested || !checkCaptureUnit()) return;
    if (!reusePreview) showCapturePreview();
    setFailedCaptureSession(null);
    setBusy(true);
    setError("");
    setMessage("Capturing jewellery and weight...");
    let photoReceived = false;
    try {
      const params = new URLSearchParams({ session_ref: String(session.id) });
      if (readingId !== undefined) params.set("reading_id", String(readingId));
      if (recordingEnabled && active && ["captured", "awaiting_confirmation", "rejected"].includes(active.status)) {
        params.set("review_id", active.id);
      }
      if (active && ["captured", "awaiting_confirmation"].includes(active.status)) params.set("replaces", active.id);
      const captured = await requestJson(`/api/captures?${params}`, { method: "POST" });
      photoReceived = true;
      setActive(captured);
      setItemCorrections({});
      // Claim the frozen event before saving corrections, which can take longer
      // than the serial event's freshness window.
      if (savePreviousCorrections && active?.status === "awaiting_confirmation" && active.classification?.items?.length) {
        setMessage("Saving manual corrections for gallery matching...");
        await requestJson(`/api/captures/${active.id}/corrections`, {
          method: "POST", body: JSON.stringify(classificationPayload()),
        });
      }
      await reviewCapture(captured);
    } catch (reason: any) {
      setError(reason.message);
      if (!photoReceived) setFailedCaptureSession(session.id);
      setMessage("Please recapture after placing gold jewellery on the testbed and removing foreign objects.");
    } finally {
      setCapturePending(false);
      setCapturePreview(null);
      setBusy(false);
    }
  }

  async function captureTare(readingId?: number) {
    if (!tareSession || tareCapture?.packet_number || tareRequest.current
        || (!standalone && (!activeTareJobId || loadedTareJobId !== activeTareJobId))
        || !checkCaptureUnit()) return;
    const controller = new AbortController();
    tareRequest.current = controller;
    setBusy(true);
    setError("");
    setMessage(`Capturing ${tareMode} tare weight...`);
    try {
      const captured = await requestJson(`/api/tare-captures${readingId === undefined ? "" : `?reading_id=${readingId}`}`, {
        method: "POST",
        body: JSON.stringify({ mode: tareMode, session_ref: tareSession.id, job_id: activeTareJobId }),
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      setTareCapture(captured);
      if (captured.packet_number) {
        setHistoryVersion(version => version + 1);
        setMessage(assignedTare
          ? "Review the packet ID and weight, then confirm upload."
          : `Accepted ${tareMode} tare for ${tareSession.session_id}. ${captured.packet_verification}`);
      } else {
        setMessage("Adjust the packet and try the scan again.");
      }
    } catch (reason: any) {
      if (!controller.signal.aborted) {
        setError(reason.message);
        setMessage("Ready to try the tare capture again.");
      }
    } finally {
      if (tareRequest.current === controller) {
        tareRequest.current = null;
        setBusy(false);
      }
    }
  }

  async function confirmTareUpload() {
    if (!assignedTareMode || !activeTareJobId || loadedTareJobId !== activeTareJobId
        || !tareCapture?.packet_number || tareRequest.current) return;
    const controller = new AbortController();
    tareRequest.current = controller;
    setBusy(true);
    setError("");
    try {
      await requestJson(`/api/los/${assignedTareMode}-capture/${tareCapture.id}/confirm`, {
        method: "POST", signal: controller.signal,
      });
      if (!controller.signal.aborted) setMessage(`Sending ${assignedTareMode} evidence to EMBSYS LOS.`);
    } catch (reason) {
      if (!controller.signal.aborted) {
        setError(reason instanceof Error ? reason.message : `Could not confirm the ${assignedTareMode} tare.`);
      }
    } finally {
      if (tareRequest.current === controller) {
        tareRequest.current = null;
        setBusy(false);
      }
    }
  }

  function classificationPayload() {
    return {
      items: (active?.classification?.items || []).map((item: any) => ({
        index: item.index,
        label: itemCorrections[item.index] || item.predicted_label,
        learn: (itemCorrections[item.index] || item.predicted_label) !== item.predicted_label
          || String(item.predicted_label).trim().toLowerCase() === "not gold jewelry",
      })),
    };
  }

  async function recapture() {
    if (live.scale?.model === "accet_cg1003l") {
      setError("");
      setMessage("Press the ACZET scale button in grams (g) to recapture. Your corrections will be saved with the next capture.");
      return;
    }
    if (!checkCaptureUnit()) return;
    showCapturePreview();
    setBusy(true);
    setError("");
    try {
      if (active?.status === "awaiting_confirmation" && active.classification?.items?.length) {
        setMessage("Saving manual corrections for gallery matching...");
        await requestJson(`/api/captures/${active.id}/corrections`, {
          method: "POST",
          body: JSON.stringify(classificationPayload()),
        });
      }
      await capture(true);
    } catch (reason: any) {
      setError(reason.message);
      setMessage("Corrections could not be saved. Please retry recapture.");
    } finally {
      setCapturePending(false);
      setCapturePreview(null);
      setBusy(false);
    }
  }

  async function confirmItems() {
    if (!active || !canConfirmItems) return;
    setBusy(true);
    setError("");
    sessionMutation.current += 1;
    try {
      const next = await requestJson(`/api/captures/${active.id}/confirm`, {
        method: "POST",
        body: JSON.stringify(active.group_photo ? {} : classificationPayload()),
      });
      sessionMutation.current += 1;
      setSession(next.session);
      startNew();
      setMessage(active.group_photo ? "Group photo saved." : "Individual jewel confirmed.");
    } catch (reason: any) {
      setError(reason.message);
    } finally {
      setBusy(false);
    }
  }

  function startNew() {
    setActive(null);
    setCapturePreview(null);
    setItemCorrections({});
    setError("");
    setMessage("Place the next piece or pieces and check the weight.");
  }

  const stage = useMemo(() => {
    if (capturePending) return "preparing";
    if (active?.status === "rejected") return "rejected";
    if (active?.status === "captured" || active?.status === "awaiting_confirmation") return "confirm";
    return "capture";
  }, [active, capturePending]);

  useEffect(() => {
    if (!los?.enabled) return;
    const controller = new AbortController();
    let retryTimer: number | undefined;
    setSession(null);
    setActive(null);
    if (tareRequest.current) {
      tareRequest.current.abort();
      tareRequest.current = null;
      setBusy(false);
    }
    setTareSession(null);
    setTareCapture(null);
    setLoadedTareJobId(null);
    setCaptureTab("jewellery");
    setTareMode("pledge");
    setItemCorrections({});
    setFinishRequested(false);
    setError("");
    if (assignedSessionId === null) return () => controller.abort();

    const loadAssignment = async () => {
      let loaded = false;
      try {
        if (assignedTareMode) {
          const result = await requestJson(`/api/los/${assignedTareMode}-capture`, {
            cache: "no-store", signal: controller.signal,
          });
          if (controller.signal.aborted) return;
          loaded = true;
          setCaptureTab("tare");
          setTareMode(assignedTareMode);
          setSetupOpen(false);
          setTareSession({
            ...result.session,
            packet_number: result.expected_packet_number ?? result.session.packet_number,
          });
          setTareCapture(result.capture);
          setLoadedTareJobId(activeTareJobId);
          setError("");
          setMessage(result.capture?.packet_number
            ? "Review the packet ID and weight, then confirm upload."
            : "Place the packet on the scale with its label visible.");
          return;
        }
        const next: SessionDetail = await requestJson(`/api/sessions/${assignedSessionId}`, {
          cache: "no-store", signal: controller.signal,
        });
        if (controller.signal.aborted) return;
        loaded = true;
        setError("");
        const pending = next.pending_capture;
        setCaptureTab("jewellery");
        setSetupOpen(false);
        setSession(next);
        setActive(pending);
        setMessage("Continue with jewellery capture.");
        if (pending?.status === "captured" && !pending.group_photo) {
          const reviewed = await requestJson(`/api/captures/${pending.id}/item-type`, {
            method: "POST", signal: controller.signal,
          });
          if (controller.signal.aborted) return;
          setActive(reviewed);
          setItemCorrections(Object.fromEntries((reviewed.classification?.items || []).map(
            (item: any) => [item.index, item.confirmed_label || item.predicted_label],
          )));
          setMessage(reviewed.status === "rejected" ? reviewed.rejection_reason : "Review the photo and confirm.");
        } else if (pending) {
          setItemCorrections(Object.fromEntries((pending.classification?.items || []).map(
            (item: any) => [item.index, item.confirmed_label || item.predicted_label],
          )));
        }
      } catch (reason) {
        if (!controller.signal.aborted) {
          setError(reason instanceof Error ? reason.message : "Could not open the LOS assignment.");
          if (!loaded) retryTimer = window.setTimeout(loadAssignment, 1200);
        }
      }
    };
    void loadAssignment();
    return () => {
      controller.abort();
      window.clearTimeout(retryTimer);
    };
  }, [los?.enabled, los?.job_id, assignedSessionId, assignedTareMode, activeTareJobId, live.run_id]);

  const currentSessionId = session?.id;
  const hasBackgroundJobs = Boolean(session?.processing_count);
  useEffect(() => {
    if (!hasBackgroundJobs || currentSessionId === undefined) return;
    const controller = new AbortController();
    let timer: number;
    const update = async () => {
      const version = sessionMutation.current;
      try {
        const next: SessionDetail = await requestJson(`/api/sessions/${currentSessionId}`, {
          cache: "no-store", signal: controller.signal,
        });
        if (!controller.signal.aborted && version === sessionMutation.current) {
          setSession(current => current?.id === next.id ? next : current);
        }
      } catch {
        // Retry when the backend is available again.
      }
      if (!controller.signal.aborted) timer = window.setTimeout(update, 1200);
    };
    timer = window.setTimeout(update, 1200);
    return () => { controller.abort(); window.clearTimeout(timer); };
  }, [currentSessionId, hasBackgroundJobs]);

  useEffect(() => {
    if (!finishRequested || hasBackgroundJobs || busy) return;
    if (session?.failed_captures.length) {
      setFinishRequested(false);
      setError("Remove the failed captures before finishing.");
    } else if (session) {
      void finishSession();
    }
  }, [finishRequested, hasBackgroundJobs, busy, session]);

  const scaleButtonCapture = live.scale?.model === "accet_cg1003l";
  useEffect(() => {
    const id = live.scale?.capture_event_id;
    const previous = scaleEventRef.current;
    scaleEventRef.current = id == null ? previous : Math.max(previous ?? 0, id);
    // Establish a baseline on load. Never replay a previous button press.
    if (!scaleButtonCapture || previous === null || !id || id <= previous) return;
    if (!showWorkflow) return;
    if (captureTab === "jewellery" && (!session || session.jewellery_completed_at || finishRequested || tooManyIndividuals)) return;
    if (captureTab === "tare" && (!tareSession || tareCapture?.packet_number)) return;
    const action = scaleCaptureAction({
      setupOpen, busy: busy || scaleCaptureBusyRef.current, settingsSaving,
      cameraReady, captureTab, stage, ageMs: live.scale?.age_ms,
    });
    if (!action) return;
    scaleCaptureBusyRef.current = true;
    const task = action === "tare" ? captureTare(id) : capture(false, id, action === "recapture");
    void task.finally(() => { scaleCaptureBusyRef.current = false; });
  }, [live.scale?.capture_event_id, scaleButtonCapture]);

  async function saveModels() {
    setSettingsSaving(true);
    setSettingsNotice("");
    try {
      const models = Object.fromEntries(CAPTURE_MODELS.map(([key]) => [key, modelDraft[key] ?? true]));
      const data = await requestJson("/api/settings/models", { method: "PUT", body: JSON.stringify(models) });
      setSettings(data.settings);
      setModelDraft(data.settings.models);
      setSettingsNotice("Models applied. The next capture uses these settings immediately; no restart needed.");
    } catch (err: any) { setSettingsNotice(err.message || "Unable to apply model settings."); }
    finally { setSettingsSaving(false); }
  }

  async function saveStoneAnalysis() {
    setSettingsSaving(true);
    setSettingsNotice("");
    try {
      const data = await requestJson("/api/settings/stone-analysis", { method: "PUT", body: JSON.stringify({ enable_weight_estimation: stoneWeightEnabled }) });
      setSettings(data.settings);
      setSettingsNotice("Stone analysis settings saved for future captures on every scale.");
    } catch (err: any) { setSettingsNotice(err.message || "Unable to save stone analysis settings."); }
    finally { setSettingsSaving(false); }
  }

  const weight = live.scale?.connected ? (live.scale?.value ?? live.scale?.weight_g) : undefined;
  const weightUnit = live.scale?.unit || "g";
  const weightPrecision = live.scale?.model !== "embsys_wm" ? 3 : 2;
  const media = active?.media || {};
  const recordingSession = live.capture_session?.scope === session?.id && live.capture_session?.operation === "capture_jewellery"
    ? live.capture_session : null;
  const detectedItems = active?.classification?.items || [];
  const predictedNotGoldItems = detectedItems.filter(
    (item: any) => String(item.predicted_label || "").trim().toLowerCase() === "not gold jewelry",
  );
  const selectedNotGoldItems = detectedItems.filter(
    (item: any) => String(itemCorrections[item.index] || item.predicted_label || "").trim().toLowerCase() === "not gold jewelry",
  );
  const hasNotGoldPrediction = predictedNotGoldItems.length > 0;
  const sessionCount = Number(sessionCountInput);
  const validSessionCount = Number.isInteger(sessionCount) && sessionCount >= 1 && sessionCount <= 999;
  const detectedCount = active?.classification?.count ?? 0;
  const groupReview = Boolean(active?.group_photo);
  const groupReady = Boolean(session?.group_capture_ready);
  const nextJewel = (session?.confirmed_individual_count ?? 0) + 1;
  const targetCount = session?.declared_piece_count;
  const tooManyIndividuals = targetCount != null && nextJewel > targetCount + 1;
  const canConfirmItems = groupReview ? active?.status === "captured" : (
    active?.status === "awaiting_confirmation" && detectedCount === 1
      && detectedItems.length === 1 && selectedNotGoldItems.length === 0 && !hasNotGoldPrediction
  );
  const reviewing = stage === "confirm" || stage === "preparing";
  const groupCaptured = Boolean(session?.captures.some(capture => capture.additional_group));
  const canFinish = Boolean(session && (targetCount != null ? groupReady : session.individual_count)
    && (!los?.enabled || groupCaptured) && !reviewing && !session.failed_captures.length);
  const showWorkflow = standalone || (
    assignedSessionId !== null && (assignedTare
      ? activeTareJobId === loadedTareJobId && assignedSessionId === tareSession?.id
      : assignedSessionId === session?.id)
  );
  useEffect(() => {
    if (captureTab === "tare" && tareCapture && showWorkflow && !setupOpen) {
      tareCaptureCardRef.current?.scrollIntoView({ block: "nearest" });
    }
  }, [captureTab, tareCapture, showWorkflow, setupOpen]);

  const cameraAdapting = Boolean(live.camera?.connected && live.camera?.capture_ready === false);
  const cameraReady = Boolean(
    live.camera?.connected
    && typeof live.camera?.frame_age_ms === "number"
    && live.camera.frame_age_ms < 2000
    && live.camera?.capture_ready !== false
  );
  useEffect(() => {
    // LOS assignments are armed by the backend. Standalone mode may resume an
    // existing session or return from tare, so arm silently when its camera is ready.
    if (!standalone || !recordingEnabled || !session || session.jewellery_completed_at ||
        captureTab !== "jewellery" || stage !== "capture" || busy || setupOpen ||
        !cameraReady || recordingSession) return;
    let cancelled = false;
    requestJson(`/api/capture-session?session_ref=${session.id}&automatic=true`, { method: "POST" })
      .then(current => {
        if (current && !cancelled) setLive((previous: any) => ({ ...previous, capture_session: current }));
      }).catch(() => {});
    return () => { cancelled = true; };
  }, [standalone, recordingEnabled, session?.id, session?.jewellery_completed_at,
      captureTab, stage, busy, setupOpen, cameraReady, recordingSession?.id]);
  useEffect(() => {
    if (!standalone || !recordingEnabled || captureTab !== "tare" || !tareSession ||
        tareCapture?.packet_number || busy || setupOpen || !cameraReady ||
        (live.capture_session?.scope === tareSession.id && live.capture_session?.operation === tareMode)) return;
    let cancelled = false;
    requestJson(`/api/tare-recording-session?session_ref=${tareSession.id}&mode=${tareMode}`, { method: "POST" })
      .then(current => {
        if (current && !cancelled) setLive((previous: any) => ({ ...previous, capture_session: current }));
      }).catch(() => {});
    return () => { cancelled = true; };
  }, [standalone, recordingEnabled, captureTab, tareSession?.id, tareMode,
      tareCapture?.packet_number, busy, setupOpen, cameraReady, live.capture_session?.id]);
  const captureDeviceStatus = !cameraReady ? "Waiting for camera"
    : !live.scale?.connected ? "Waiting for scale"
    : scaleButtonCapture ? "Use scale button" : "Ready to capture";
  const captureFailed = stage === "capture" && session?.id === failedCaptureSession;
  const jewelleryStatus = session?.jewellery_completed_at ? "Capture complete"
    : finishRequested ? "Finishing jewellery"
    : stage === "preparing" ? "Checking photo"
    : stage === "rejected" || captureFailed ? "Recapture required"
    : stage === "confirm" ? groupReview ? "Review group photo" : `Review J${nextJewel}`
    : session?.failed_captures.length || tooManyIndividuals ? "Captures need attention"
    : canFinish ? "Ready to finish"
    : captureDeviceStatus;
  const tareLabel = tareMode === "release" ? "Release" : "Pledge";
  const needsRecapture = stage === "rejected" || captureFailed || (
    stage === "confirm" && !canConfirmItems && active?.status !== "captured"
  );
  const captureTone: StatusTone = needsRecapture || session?.failed_captures.length || tooManyIndividuals ? "danger"
    : stage === "preparing" || finishRequested ? "working"
    : session?.jewellery_completed_at || (cameraReady && live.scale?.connected) ? "success" : "warning";
  const recaptureLabel = scaleButtonCapture ? "Press the scale button in grams to recapture" : "Recapture image";
  const cameraStatus = live.camera?.anti_flicker?.status === "UNAVAILABLE" ? "Filter unavailable"
    : cameraAdapting ? "Adjusting lighting…" : cameraReady ? "Camera ready" : "Camera unavailable";
  const tareAccepted = Boolean(tareCapture?.packet_number);
  const tareStatus = busy ? tareAccepted ? "Confirming upload…" : "Checking packet…"
    : tareAccepted ? `${tareLabel} tare captured`
    : tareCapture ? "Scan failed · retake required"
    : captureDeviceStatus;
  const tareWeight = tareAccepted ? tareCapture?.weight_g : weight;
  const losAssignment = los?.phase === "uploading" ? "Uploading to LOS"
    : los?.phase === "cancelling" ? "Cancelling assignment" : "Assigned by LOS";
  const losTareLabel = los?.operation === "pledge" ? "Pledge tare" : los?.operation === "release" ? "Release tare" : null;
  const losCaptureStatus = los?.phase === "uploading" ? losTareLabel ? `${losTareLabel} captured` : "Capture complete"
    : los?.phase === "cancelling" ? "Capture stopped" : "Loading assignment";
  const liveDate = currentTime.toLocaleDateString("en-IN", {
    day: "2-digit", month: "2-digit", year: "numeric",
  });
  const liveTime = currentTime.toLocaleTimeString("en-IN", {
    hour: "2-digit", minute: "2-digit", second: "2-digit",
  });

  return (
    <div className="appShell">
      <header className="topbar">
        <div className="brandBlock">
          <img src="/brand/company" alt="EMBSYS" className="companyLogo" />
          <div className="brandDivider" />
          <div>
            <h1>{document.title}</h1>
          </div>
        </div>
        <div className="topbarActions">
          {calling.button}
          <IconLink name="reports" label="Reports" title="Open reports in a new tab" className="topbarTool" href="/reports" target="_blank" rel="noreferrer" />
          <IconButton name="power" className="topbarTool shutdownTool"
            label={shuttingDown ? "Shutting down" : "Shut down"}
            title={busy || hasBackgroundJobs ? "Wait for the current capture or analysis to finish" : "Safely shut down the station"}
            onClick={shutdownBackend} disabled={shuttingDown || busy || hasBackgroundJobs} />
        </div>
      </header>

      {calling.view}
      <main inert={calling.incoming || undefined} style={calling.open ? { display: "none" } : undefined} className={`workspace ${setupOpen ? "setupWorkspace" : ""} ${session?.jewellery_completed_at && captureTab === "jewellery" ? "resultsWorkspace" : ""}`}>
        <section className="cameraCard">
          <div className="cameraHeader">
            <div className="cameraTelemetry">
              <StatusLabel tone={live.camera?.connected ? "success" : "danger"} title="Camera stream">
                {live.camera?.connected ? "Live" : "Offline"}
              </StatusLabel>
              <span className="fpsLabel" title="Frames per second">FPS <strong>{live.camera?.stream_fps > 0 ? live.camera.stream_fps.toFixed(1) : "—"}</strong></span>
            </div>
            <div className="cameraHeaderActions">
              <IconButton name="reconnect" className={cameraReconnecting ? "isSpinning" : ""} label="Reconnect camera" onClick={reconnectCamera} disabled={cameraReconnecting || settingsSaving} />
              <IconButton name="gear" ref={settingsButtonRef} className={setupOpen ? "selected" : ""} label="Settings" aria-expanded={setupOpen} aria-controls={setupOpen ? "station-settings" : undefined} onClick={toggleSettings} />
            </div>
          </div>
          <div
            className="cameraArea"
            ref={cameraAreaRef}
            style={live.camera?.resolution?.[0] && live.camera?.resolution?.[1]
              ? { aspectRatio: `${live.camera.resolution[0]} / ${live.camera.resolution[1]}` }
              : undefined}
          >
            <img
              ref={cameraImageRef}
              src={calling.open ? undefined : videoSrc}
              alt="Live jewellery camera"
              onLoad={drawRois}
              onError={retryVideoStream}
            />
            <canvas
              ref={canvasRef}
              className={`roiCanvas ${setupOpen && settingsSection === "areas" && drawingTarget ? "active" : ""}`}
              aria-label="Draw camera area"
              onPointerDown={event => {
                if (!event.isPrimary || !drawingTarget || !setupOpen || settingsSection !== "areas") return;
                const point = pointerPosition(event);
                if (!point) return;
                dragRef.current = { ...point, target: drawingTarget };
                event.currentTarget.setPointerCapture(event.pointerId);
              }}
              onPointerMove={event => {
                const start = dragRef.current;
                const point = pointerPosition(event);
                if (!start || !point) return;
                const roi = { x: Math.min(start.x, point.x), y: Math.min(start.y, point.y), width: Math.abs(point.x - start.x), height: Math.abs(point.y - start.y) };
                if (roi.width > .005 && roi.height > .005) setDraftRois(current => ({ ...current, [start.target]: roi }));
              }}
              onPointerUp={event => { dragRef.current = null; if (event.currentTarget.hasPointerCapture(event.pointerId)) event.currentTarget.releasePointerCapture(event.pointerId); }}
              onPointerCancel={() => { dragRef.current = null; }}
            />
            <div className="liveWeightOverlay" aria-label="Live scale weight">
              <span>Live weight</span>
              <strong>{typeof weight === "number" ? weight.toFixed(weightPrecision) : "--"}<small>{weightUnit}</small></strong>
            </div>
            {!cameraReady && !cameraAdapting && (
              <div className="cameraUnavailable" role="status">
                <StatusLabel tone="warning">{cameraReconnecting ? "Reconnecting camera…" : "Waiting for camera"}</StatusLabel>
              </div>
            )}
          </div>

        </section>

        <aside className="controlCard">
          <div className="deviceStrip" aria-label="Device status">
            <StatusLabel tone={cameraAdapting ? "working" : cameraReady && live.camera?.anti_flicker?.status !== "UNAVAILABLE" ? "success" : "warning"}>{cameraStatus}</StatusLabel>
            <StatusLabel tone={live.scale?.connected ? "success" : "warning"} title={live.scale?.error || live.scale?.port}>
              {live.scale?.connected ? "Scale connected" : live.scale?.status || "Scale reconnecting"}
            </StatusLabel>
          </div>

          {setupOpen && <section id="station-settings" className="settingsPanel" aria-label="Station settings">
            <div className="settingsHeading">
              <h2>Settings</h2>
              <IconButton name="close" label="Close settings" ref={closeSettingsRef} onClick={() => { toggleSettings(); settingsButtonRef.current?.focus(); }} />
            </div>
            <div className="settingsLayout">
              <nav className="settingsNav" aria-label="Settings categories">
                <button title="View LOS station settings" aria-current={settingsSection === "los" ? "page" : undefined} onClick={() => { setSettingsSection("los"); setDrawingTarget(null); setSettingsNotice(""); }}>LOS station</button>
                <button title="Adjust camera flicker compensation" aria-current={settingsSection === "flicker" ? "page" : undefined} onClick={() => { setSettingsSection("flicker"); setDrawingTarget(null); setSettingsNotice(""); }}>Camera flicker</button>
                <button title="Set the testbed, marker and lighting guide areas" aria-current={settingsSection === "areas" ? "page" : undefined} onClick={() => { setSettingsSection("areas"); setSettingsNotice(""); }}>Testbed guide area</button>
                <button title="Set the live camera orientation" aria-current={settingsSection === "rotation" ? "page" : undefined} onClick={() => { setSettingsSection("rotation"); setDrawingTarget(null); dragRef.current = null; setSettingsNotice(""); }}>Camera rotation</button>
                <button title="Select the connected weight scale" aria-current={settingsSection === "scale" ? "page" : undefined} onClick={() => { setSettingsSection("scale"); setDrawingTarget(null); dragRef.current = null; setSettingsNotice(""); }}>Weight scale</button>
                <button title="Select the packet scanner model" aria-current={settingsSection === "packet" ? "page" : undefined} onClick={() => { setSettingsSection("packet"); setDrawingTarget(null); dragRef.current = null; setSettingsNotice(""); }}>Packet scanner</button>
                <button title="Set capture video recording preferences" aria-current={settingsSection === "recording" ? "page" : undefined} onClick={() => { setSettingsSection("recording"); setDrawingTarget(null); setSettingsNotice(""); }}>Capture video</button>
                <button title="Configure stone analysis" aria-current={settingsSection === "stones" ? "page" : undefined} onClick={() => { setSettingsSection("stones"); setDrawingTarget(null); dragRef.current = null; setSettingsNotice(""); }}>Stone analysis</button>
                <button title="Configure capture validation models" aria-current={settingsSection === "models" ? "page" : undefined} onClick={() => { setSettingsSection("models"); setDrawingTarget(null); dragRef.current = null; setSettingsNotice(""); }}>Models</button>
              </nav>
              <div className="settingsContent" key={settingsSection} tabIndex={0} role="region" aria-label="Settings options">
                {!settings ? <p role="status">Loading settings…</p> : settingsSection === "los" ? <>
                  <h3>LOS station</h3>
                  <div className="filterStatus" role="status">
                    <strong>{los?.enabled ? los.station_id || "Station ID required" : "Standalone capture"}</strong>
                    {los?.branch_code && <span>Configured branch {los.branch_code}</span>}
                    {los?.message && <span>{los.message}</span>}
                  </div>
                  {Boolean(los?.pending_video_updates) && <p role="status">{los.pending_video_updates} loan video update(s) awaiting compression or LOS delivery.</p>}
                  <p>To connect this device, use the station ID and token issued by your LOS administrator for its assigned branch. Run <code>bash app.sh pair-los</code> on Ubuntu or <code>py -3.10 scripts/setup_los_station.py</code> on Windows, then restart the app.</p>
                </> : settingsSection === "flicker" ? <>
                  <h3>Flicker removal</h3><p>Choose the method that works best with your lighting. Watch the live camera as it settles.</p>
                  <label htmlFor="flicker-method">Correction method</label>
                  <select id="flicker-method" value={flickerMode} disabled={settingsSaving} onChange={event => { setFlickerMode(event.target.value); setSettingsNotice(""); }}>{FLICKER_METHODS.filter(([value]) => hardwarePlatform === "linux" || !["adaptive", "shutter_100", "shutter_50"].includes(value)).map(([value, label]) => <option key={value} value={value}>{label}</option>)}</select>
                  <p className="methodDescription">{FLICKER_METHODS.find(([value]) => value === flickerMode)?.[2]}</p>
                  <div className="filterStatus" role="status"><strong>{live.camera?.anti_flicker?.status === "UNAVAILABLE" ? "Method unavailable" : cameraAdapting ? "Filter settling" : cameraReady ? "Camera ready" : "Waiting for camera"}</strong><span>{live.camera?.anti_flicker?.method || live.camera?.exposure?.requested_shutter || FLICKER_METHODS.find(([value]) => value === settings.camera.anti_flicker_mode)?.[1]}</span>
                    {live.camera?.anti_flicker?.target_frames > 1 && <span>{live.camera.anti_flicker.averaged_frames} / {live.camera.anti_flicker.target_frames} frames · keep jewellery still</span>}
                    {(live.camera?.anti_flicker?.detail || live.camera?.anti_flicker?.adaptive?.error || live.camera?.error) && <span className="errorText">{live.camera.anti_flicker?.detail || live.camera.anti_flicker?.adaptive?.error || live.camera.error}</span>}
                  </div>
                  <button className="primary" disabled={settingsSaving || (busy || hasBackgroundJobs)} title="Apply the selected flicker method" onClick={saveFlicker}>{settingsSaving ? "Applying…" : "Apply method"}</button>
                  {(busy || hasBackgroundJobs) && <p>Camera changes are available when the current capture finishes. Analysis continues while settings are open.</p>}
                </> : settingsSection === "scale" ? <>
                  <h3>Weight scale</h3>
                  <p>Select the scale connected to this station. Only readings in grams can be captured.</p>
                  <label htmlFor="scale-model">Scale model</label>
                  <select id="scale-model" value={scaleModel} disabled={settingsSaving} onChange={event => { setScaleModel(event.target.value); setSettingsNotice(""); }}>
                    <option value="embsys_wm">EMBSYS WM</option>
                    <option value="essae_jx500">ESSAE JX500</option>
                    <option value="accet_cg1003l">ACZET CG1003L</option>
                  </select>
                  {scaleModel === "accet_cg1003l"
                    ? <p>ACZET CG1003L uses 9600 baud and detects its USB port when you press the scale button. After applying, close settings and press the scale button to capture the selected jewellery or tare process. Keep the AprilTag visible for jewellery capture. Tare capture does not require an AprilTag. Capture works only in grams (g). For any other unit, change the weight scale mode to grams before pressing the scale button.</p>
                    : <p>ESSAE JX500 finds its USB port automatically, including when the port number changes. Its decoded USB output must be connected.</p>}
                  <div className="filterStatus" role="status"><strong>{live.scale?.status || "Waiting for scale"}</strong><span>{live.scale?.port || "Searching for USB scale"}</span>{live.scale?.error && <span>{live.scale.error}</span>}</div>
                  <button className="primary" disabled={settingsSaving || busy || hasBackgroundJobs} title="Apply the selected weight scale" onClick={saveScale}>{settingsSaving ? "Applying..." : "Apply scale"}</button>
                </> : settingsSection === "packet" ? <>
                  <h3>Packet scanner</h3>
                  <label htmlFor="packet-model">Packet model</label>
                  <select id="packet-model" value={packetModel} disabled={settingsSaving} onChange={event => { setPacketModel(event.target.value); setSettingsNotice(""); }}>
                    <option value="embsys">Embsys packet</option>
                    <option value="iifl">IIFL packet</option>
                    <option value="manapuram">Manapuram Packet</option>
                    <option value="fedbank">FED Bank packet</option>
                  </select>
                  <button className="primary" disabled={settingsSaving || busy} title="Apply the selected packet scanner" onClick={savePacketModel}>{settingsSaving ? "Applying…" : "Apply packet model"}</button>
                </> : settingsSection === "recording" ? <>
                  <h3>Capture video</h3>
                  <label><input type="checkbox" checked={recordVideoDraft} disabled={settingsSaving} onChange={event => setRecordVideoDraft(event.target.checked)} /> Enable video recording</label>
                  <p>Recording is armed automatically when LOS assigns jewellery capture and for each subsequent jewel or group photo. A hand entry or weight change starts recording. Capture pauses recording during review; activity resumes it. One merged loan video and the updated report are uploaded to LOS separately.</p>
                  <button className="primary" disabled={settingsSaving || busy} title="Save capture video recording preferences" onClick={saveRecordingSettings}>{settingsSaving ? "Saving…" : "Save video settings"}</button>
                </> : settingsSection === "stones" ? <>
                  <h3>Stone analysis</h3>
                  <label><input type="checkbox" checked={stoneWeightEnabled} disabled={settingsSaving} onChange={event => { setStoneWeightEnabled(event.target.checked); setSettingsNotice(""); }} /> Enable stone weight estimation</label>
                  <p>Show estimated stone and net weights for single-jewel captures. Applies to every weight scale. When disabled, only the captured scale weight is printed. Color, count and size analysis continues.</p>
                  <button className="primary" disabled={settingsSaving || busy || hasBackgroundJobs} title="Save stone analysis preferences" onClick={saveStoneAnalysis}>{settingsSaving ? "Saving..." : "Save stone analysis"}</button>
                </> : settingsSection === "models" ? <>
                  <h3>Models</h3>
                  <p>Enable or disable capture checks, then apply. Changes take effect on the next capture across every scale. Captures already taken keep their saved settings; recapture to use your changes.</p>
                  <div className="modelSettingsList">
                    {CAPTURE_MODELS.map(([key, label, description]) => <div className="modelSetting" key={key}>
                      <label><input type="checkbox" checked={modelDraft[key] ?? true} disabled={settingsSaving} onChange={event => { setModelDraft(current => ({ ...current, [key]: event.target.checked })); setSettingsNotice(""); }} /> {label}</label>
                      <span className="modelSettingState">{modelDraft[key] === false ? "Disabled" : "Enabled"}</span>
                      <p>{description}</p>
                      {["component_presence", "rim_filter"].includes(key) && modelDraft.foreign_objects === false && <p className="methodDescription">Bypassed while the anomaly model is disabled.</p>}
                    </div>)}
                  </div>
                  <p>Testbed detection, AprilTag calibration, jewellery type classification, bead detection and stone/dimension analysis continue as required by the workflow.</p>
                  <button className="primary" disabled={settingsSaving} title="Apply the capture checks to future captures" onClick={saveModels}>{settingsSaving ? "Applying..." : "Apply models"}</button>
                </> : settingsSection === "rotation" ? <>
                  <h3>Camera rotation</h3>
                  <p>Choose the camera orientation. Both options keep the full-resolution image at 1080 × 1920.</p>
                  <label htmlFor="camera-rotation">Orientation</label>
                  <select id="camera-rotation" value={cameraRotation} disabled={settingsSaving} onChange={event => { setCameraRotation(Number(event.target.value)); setSettingsNotice(""); }}>
                    <option value={90}>Turn right (+90°)</option>
                    <option value={-90}>Turn left (−90°)</option>
                  </select>
                  <p className="methodDescription">Directions are relative to the camera's original image. Apply to update the live view and save this orientation for future sessions.</p>
                  <button className="primary" disabled={settingsSaving || markerRefreshing || cameraReconnecting || busy || hasBackgroundJobs} title="Apply the selected camera rotation" onClick={saveRotation}>{settingsSaving ? "Applying…" : "Apply rotation"}</button>
                  {(busy || hasBackgroundJobs) && <p>Camera changes are available when the current capture finishes.</p>}
                </> : <>
                  <h3>Testbed guide area</h3><p>The tray is detected automatically using its marker and fixture. Optionally draw a loose rectangle around the tray to help selection. It can be larger than the tray; parts of the tray may extend outside it. This guide never crops the capture and is visible only here.</p>
                  <div className="areaOption"><strong>Optional testbed guide</strong><p>Capture works without a guide. The marker and tray geometry remain the main evidence.</p><button className="secondary" disabled={settingsSaving || !live.camera?.connected} title="Draw on the live camera to set the guide area" aria-pressed={drawingTarget === "testbed_guide"} onClick={() => setDrawingTarget("testbed_guide")}>Draw guide area</button><button className="textButton" title="Remove the optional guide rectangle" disabled={settingsSaving} onClick={() => { setDraftRois(current => ({ ...current, testbed_guide: null })); setDrawingTarget(null); }}>Clear guide</button></div>
                  <div className="areaOption"><strong>Marker search area</strong><p>Include the entire AprilTag with a little space around it.</p><button className="secondary" disabled={settingsSaving || !live.camera?.connected} title="Draw on the live camera around the AprilTag" aria-pressed={drawingTarget === "apriltag"} onClick={() => setDrawingTarget("apriltag")}>Draw marker area</button><button className="textButton" title="Locate the AprilTag and save its area" disabled={markerRefreshing || !cameraReady || settingsSaving || busy || hasBackgroundJobs} onClick={async () => { const data = await refreshMarkerRoi(false); if (data) setDraftRois(current => ({ ...current, apriltag: data.roi })); }}>{markerRefreshing ? "Detecting…" : "Auto-detect and save marker"}</button></div>
                  <div className="areaOption"><strong>Lighting metering area</strong><p>Used by adaptive shutter control. Leave empty to meter the centre of the image.</p><button className="secondary" disabled={settingsSaving || !live.camera?.connected} title="Draw on the live camera to set the lighting metering area" aria-pressed={drawingTarget === "processing"} onClick={() => setDrawingTarget("processing")}>Draw metering area</button><button className="textButton" title="Use the centre of the image for lighting metering" disabled={settingsSaving} onClick={() => setDraftRois(current => ({ ...current, processing: null }))}>Use default area</button></div>
                  {drawingTarget && <p className="drawingHint" role="status">Drag on the live camera to draw the {drawingTarget === "apriltag" ? "marker search" : drawingTarget === "testbed_guide" ? "testbed guide" : "lighting metering"} area. Then save your areas.</p>}
                  <button className="primary" disabled={settingsSaving || busy || hasBackgroundJobs} title="Save the guide, marker and lighting areas" onClick={saveAreas}>{settingsSaving ? "Saving…" : "Save camera areas"}</button>
                </>}
                {settingsNotice && <p className="settingsNotice" role="status">{settingsNotice}</p>}
              </div>
            </div>
          </section>}
          {!setupOpen && !showWorkflow && (losLoanId || (los?.phase === "idle" && lastUploadedLoanId)) && (
            <div className="stepBody captureWorkflow">
              <CaptureSummary
                identity={losLoanId ? `Loan ${losLoanId}` : `Last uploaded loan ${lastUploadedLoanId}`}
                assignment={losLoanId ? losAssignment : "Evidence received by LOS"}
                status={losLoanId ? losCaptureStatus : "Capture complete"}
                statusTone={los?.phase === "uploading" || !losLoanId ? "success" : undefined}
              />
            </div>
          )}
          <div className="workflowPanel" hidden={setupOpen || !showWorkflow}>
          {standalone && <div className="captureTabs" role="tablist" aria-label="Capture process">
            <button
              role="tab"
              aria-selected={captureTab === "jewellery"}
              title="Open jewellery session capture"
              className={captureTab === "jewellery" ? "selected" : ""}
              onClick={() => changeTab("jewellery")}
              disabled={busy}
            >Session Capture</button>
            <button
              role="tab"
              aria-selected={captureTab === "tare"}
              title="Open packet tare capture"
              className={captureTab === "tare" ? "selected" : ""}
              onClick={() => changeTab("tare")}
              disabled={busy}
            >Tare Weight</button>
          </div>}

          <div className={(captureTab === "jewellery" ? session : tareSession) ? "stepBody captureWorkflow" : "stepBody"}>
            {captureTab === "jewellery" && !session && (
              <>
                <h2>Start or resume a session</h2>
                <form className="openSessionForm" onSubmit={event => { event.preventDefault(); void openSession(); }}>
                  <label className="sessionField">
                    <span>Session ID</span>
                    <input value={sessionInput} required maxLength={100} onChange={event => setSessionInput(event.target.value)} />
                  </label>
                  <label className="sessionField sessionCountField">
                    <span>Total jewellery pieces</span>
                    <input type="number" min={1} max={999} step={1} required value={sessionCountInput}
                      onChange={event => setSessionCountInput(event.target.value)} />
                  </label>
                  <button type="submit" className="primary" title="Start or resume the entered session" disabled={busy || !sessionInput.trim() || !validSessionCount}>Open session</button>
                </form>
              </>
            )}

            {captureTab === "jewellery" && session && (
              <>
                <CaptureSummary
                  identity={losLoanId ? `Loan ${losLoanId}` : `Session ${session.session_id}`}
                  assignment={standalone ? undefined : losAssignment}
                  status={jewelleryStatus}
                  statusTone={captureTone}
                  session={session}
                  groupStatus={groupCaptured ? "Group photo saved" : groupReady ? (standalone ? "Group photo available" : "Group photo required") : targetCount != null ? "Group photo pending" : undefined}
                  action={standalone && (
                    <IconButton name="back" label="Back to sessions" className="secondaryTool" onClick={backToSessions} disabled={busy} />
                  )}
                />
                {session.jewellery_completed_at && <SessionResults session={session} />}
              </>
            )}

            {captureTab === "jewellery" && session && !session.jewellery_completed_at && !finishRequested && stage === "capture" && (
              <section className="stationCaptureCard">
                <div className="stationCaptureLead">
                  <div>
                    <h2>{groupReady ? "Capture a group photo" : `Capture jewel J${nextJewel}`}</h2>
                    <p>{groupReady ? "Place all jewels on the testbed." : "Place one jewel on the testbed."}</p>
                  </div>
                  <div className="stationCaptureWeight">
                    <span>Live weight</span>
                    <strong>{typeof weight === "number" ? `${weight.toFixed(weightPrecision)} ${weightUnit}` : "Waiting…"}</strong>
                  </div>
                </div>
                {tooManyIndividuals && <p role="alert">Remove extra individual captures before continuing.</p>}
                <div className="stationCaptureActions">
                  {captureFailed ? <>
                    <IconButton name="reconnect" label={recaptureLabel} className="secondaryTool needsAttention"
                      onClick={() => capture()} disabled={scaleButtonCapture || busy || tooManyIndividuals || !cameraReady || !live.scale?.connected} />
                    {scaleButtonCapture && <span className="actionHint">Use the scale button to recapture</span>}
                  </> : scaleButtonCapture ? (
                    <span className="actionHint"><StatusLabel tone={busy ? "working" : "neutral"}>
                      {busy ? "Please wait…" : "Use the scale button to capture"}
                    </StatusLabel></span>
                  ) : (
                    <button className={canFinish ? "secondary" : "primary"}
                      title={groupReady ? "Capture the jewellery group photo" : `Capture jewel J${nextJewel}`}
                      onClick={() => capture()} disabled={busy || tooManyIndividuals || !cameraReady || !live.scale?.connected}>
                      <Icon name="capture" />
                      {busy ? "Please wait…" : groupReady ? groupCaptured ? "Capture another group photo" : "Capture group photo" : `Capture J${nextJewel}`}
                    </button>
                  )}
                  {canFinish && (
                    <button className="primary" disabled={busy} title="Finish jewellery capture and prepare the report" onClick={finishSession}>Finish Jewellery</button>
                  )}
                </div>
                {recordingSession?.recording && <p className="captureMeta" role="status">
                  <StatusLabel tone="danger" title={recordingSession.recording_trigger === "weight" ? "Started by weight change"
                    : recordingSession.recording_trigger === "hand" ? "Started by hand detection" : undefined}>Recording video</StatusLabel>
                </p>}
                {!groupReady && !rois.apriltag && <p className="captureTip">Keep the AprilTag visible.</p>}
              </section>
            )}

            {captureTab === "jewellery" && stage === "preparing" && (
              <div className="capturePendingView" aria-busy="true">
                <div className="captureLoadingStatus" role="status">
                  <span className="captureSpinner" aria-hidden="true" />
                  <span>Checking photo…</span>
                </div>
                <div className="captureLoadingTrack" aria-hidden="true"><span /></div>
                {capturePreview ? (
                  <ResultImage src={capturePreview} alt="Original jewellery photo before review processing" label="Original photo · review in progress" />
                ) : (
                  <div className="capturePreviewPlaceholder">Waiting for the camera image…</div>
                )}
              </div>
            )}

            {captureTab === "jewellery" && stage === "rejected" && (
              <div className="rejectedReview">
                <h2>{active?.rejection_kind === "print_detected" ? "Printed jewellery detected — recapture required" : active?.rejection_kind === "real_print_review" || active?.rejection_kind === "real_print_unavailable" || active?.rejection_kind === "unverified_foreground" || active?.rejection_kind === "verification_unavailable" ? "Check the capture and recapture" : active?.rejection_kind === "empty_testbed" ? "Place jewellery and recapture" : active?.rejection_kind === "thread_only" ? "Thread or tassel without a jewel detected" : active?.rejection_kind === "placement" ? "Separate the jewellery and recapture" : "Other objects detected with jewellery"}</h2>
                <p>Place only jewel J{nextJewel} on the testbed before retaking the photo.</p>
                <p role="alert">{active?.rejection_regions?.length ? "Capture rejected. Check the marked regions below." : active?.rejection_reason}</p>
                {(active?.rejection_regions || []).map((region: any) => (
                  <p className="itemWarning" key={`${region.gate}-${region.tag}`}>
                    <strong>{region.tag}: {region.label}</strong>{" — "}{region.location}. {region.reason}
                  </p>
                ))}
                <div className="stationCaptureActions">
                  <IconButton name="reconnect" label={recaptureLabel} className="secondaryTool needsAttention"
                    onClick={recapture} disabled={busy || !cameraReady || !live.scale?.connected} />
                  {scaleButtonCapture && <span className="actionHint">Use the scale button to recapture</span>}
                  {canFinish && <button className="secondary" disabled={busy} title="Finish jewellery capture and prepare the report" onClick={finishSession}>Finish Jewellery</button>}
                </div>
                <ResultImage src={media.evidence} alt="Capture requiring recapture" label="Captured evidence" />
                {media.video && <IconLink name="play" label="Watch capture video" className="secondaryTool" href={media.video} target="_blank" rel="noreferrer" />}
              </div>
            )}

            {captureTab === "jewellery" && stage === "confirm" && (
              <div className="confirmationView">
                <h2>{groupReview ? "Review group photo" : `Review jewel J${nextJewel}`}</h2>
                <p className="reviewWeight">Captured weight <strong>{active?.weight_g != null ? `${active.weight_g.toFixed(weightPrecision)} g` : "Unavailable"}</strong></p>
                {recordingSession?.capture_id === active?.id && <p className="captureMeta" role="status">
                  <StatusLabel tone={recordingSession.recording_error || recordingSession.recording ? "danger" : "success"}>
                    {recordingSession.recording_error || (recordingSession.recording ? "Recording video" : "Video ready")}
                  </StatusLabel>
                </p>}
                <div className="confirmationContent">
                  <ResultImage src={media.evidence} alt="Captured jewellery" label="Captured evidence" />
                  <div className="confirmationPanel">
                    {!groupReview && detectedCount > 1 && (
                      <p role="alert">More than one jewel was detected. Leave only J{nextJewel} on the testbed and retake the photo.</p>
                    )}
                    {!groupReview && detectedItems.length === 1 && (
                      <div className="detectedItemList">
                        {detectedItems.map((item: any) => (
                          <div className="detectedItem" key={item.index}>
                            <div>
                              <strong>J{item.index}{item.recognized_object ? ` ${item.predicted_label}` : ""}</strong>
                              <span>{Math.round(Number(item.confidence || 0) * 100)}% confidence</span>
                            </div>
                            <select
                              aria-label={`Jewel ${item.index} type`}
                              value={itemCorrections[item.index] || item.predicted_label}
                              disabled={!!item.recognized_object || String(item.predicted_label).trim().toLowerCase() === "not gold jewelry"}
                              onChange={(event) => setItemCorrections((current) => ({ ...current, [item.index]: event.target.value }))}
                            >
                              {labels.map((label) => <option key={label} value={label}>{label}</option>)}
                            </select>
                            {item.gold_warning && <p className="itemWarning" role="alert">{item.gold_warning}</p>}
                            {(itemCorrections[item.index] || item.predicted_label) === COMBINED_NECK_LABEL && (
                              <p className="jewelleryTypeNote">{NECK_JEWELLERY_NOTE}</p>
                            )}
                            {(itemCorrections[item.index] || item.predicted_label) === EAR_NOSE_LABEL && (
                              <p className="jewelleryTypeNote">{EAR_NOSE_NOTE}</p>
                            )}
                          </div>
                        ))}
                      </div>
                    )}
                    {!groupReview && hasNotGoldPrediction && (
                      <div className="notGoldGate" role="alert">
                        <strong>Analysis is blocked</strong>
                        <p>
                          {predictedNotGoldItems.length === 1
                            ? `Jewel ${predictedNotGoldItems[0].index} was classified as Not Gold Jewelry.`
                            : `Jewels ${predictedNotGoldItems.map((item: any) => item.index).join(", ")} were classified as Not Gold Jewelry.`}
                          {" "}This classification cannot be overwritten. Remove the object and recapture; its Not Gold label will be saved for gallery matching.
                        </p>
                      </div>
                    )}
                    <div className="confirmationActions">
                      <IconButton name="reconnect" label={recaptureLabel} className={`secondaryTool ${needsRecapture ? "needsAttention" : ""}`}
                        onClick={recapture} disabled={busy || !cameraReady || !live.scale?.connected} />
                      <IconButton name="trash" label="Discard current capture" className="secondaryTool" disabled={busy}
                        onClick={() => active && removeCapture(active.id)} />
                      {!groupReview && active?.status === "captured" ? (
                        <button className="primary" title="Run the photo check again on this capture" onClick={retryReview} disabled={busy}>Retry photo check</button>
                      ) : (
                        <button className="primary confirmAction" title={groupReview ? "Save the group photo" : "Confirm this jewel and continue"} onClick={confirmItems} disabled={busy || !canConfirmItems}>
                          <Icon name="check" />{groupReview ? "Save group photo" : "Confirm and continue"}
                        </button>
                      )}
                    </div>
                    {scaleButtonCapture && <p className="captureMeta">Use the scale button to recapture.</p>}
                  </div>
                </div>
              </div>
            )}

            {captureTab === "jewellery" && session && !session.jewellery_completed_at && (
              <div className="jewelleryHistory">
                {hasBackgroundJobs && (
                  <p className="captureMeta" role="status"><StatusLabel tone="working">
                    {`${session.processing_count} ${session.processing_count === 1 ? "capture" : "captures"} processing`}
                  </StatusLabel></p>
                )}
                <SessionProgress session={session} disabled={busy || reviewing || finishRequested} onRemove={removeCapture} />
              </div>
            )}

            {captureTab === "tare" && (
              <>
                {standalone && (
                  <div className="tareModeButtons tareModePicker" role="group" aria-label="Tare capture mode">
                    <button className={tareMode === "pledge" ? "selected" : ""} disabled={busy} title="Capture a pledge packet tare" onClick={() => selectTareMode("pledge")}>Pledge tare</button>
                    <button className={tareMode === "release" ? "selected" : ""} disabled={busy} title="Capture a release packet tare" onClick={() => selectTareMode("release")}>Release tare</button>
                  </div>
                )}
                {!tareSession ? (
                  <SessionHistory key={tareMode} mode={tareMode} refresh={historyVersion} disabled={busy} onSelect={selection => {
                    setTareSession(selection);
                    setTareCapture(null);
                    setError("");
                    setMessage("Place the packet with its label visible.");
                  }} />
                ) : (
                  <>
                    <CaptureSummary
                      identity={losLoanId ? `Loan ${losLoanId}` : `Session ${tareSession.session_id}`}
                      assignment={assignedTare ? losAssignment : undefined}
                      status={tareStatus}
                      statusTone={busy ? "working" : tareAccepted ? "success" : tareCapture ? "danger"
                        : cameraReady && live.scale?.connected ? "success" : "warning"}
                      action={standalone && (
                        <IconButton name="back" label="Back to tare sessions" className="secondaryTool" disabled={busy} onClick={() => {
                          void stopRecordingSession();
                          setTareSession(null); setTareCapture(null); setError(""); setMessage("");
                        }} />
                      )}
                    />
                    <section ref={tareCaptureCardRef} className="stationCaptureCard tareCaptureCard">
                      <div className="stationCaptureLead">
                        <div>
                          <h2>{tareAccepted ? `${tareLabel} tare details` : `Capture ${tareMode} tare`}</h2>
                          {tareAccepted ? (
                            <p>Packet ID <strong>{tareCapture?.packet_number}</strong></p>
                          ) : (
                            <p>{tareCapture ? "Adjust the packet so the label is clear, then retake the photo." : "Place the packet on the scale with the label visible."}</p>
                          )}
                          {!tareAccepted && tareSession.packet_number && <p>Pledge packet <strong>{tareSession.packet_number}</strong></p>}
                        </div>
                        <div className="stationCaptureWeight">
                          <span>{tareAccepted ? "Captured weight" : "Live weight"}</span>
                          <strong>{typeof tareWeight === "number" ? `${tareWeight.toFixed(weightPrecision)} ${tareAccepted ? "g" : weightUnit}` : tareAccepted ? "Unavailable" : "Waiting…"}</strong>
                        </div>
                      </div>
                      {live.capture_session?.scope === tareSession.id && live.capture_session?.operation === tareMode &&
                        live.capture_session?.recording && <p className="captureMeta" role="status"><StatusLabel tone="danger">Recording tare video</StatusLabel></p>}
                      {tareCapture && !tareAccepted && tareCapture.packet_verification && (
                        <p className="itemWarning tareScanWarning" role="alert">{tareCapture.packet_verification}</p>
                      )}
                      {!tareAccepted && (
                        <div className="stationCaptureActions">
                          {tareCapture ? <>
                            <IconButton name="reconnect" label={scaleButtonCapture ? "Press the scale button to retake the packet photo" : "Retake packet photo"}
                              className="secondaryTool needsAttention" onClick={() => captureTare()}
                              disabled={scaleButtonCapture || busy || !cameraReady || !live.scale?.connected} />
                            <span className="actionHint">{busy ? "Checking packet…" : scaleButtonCapture ? "Use the scale button to retake" : "Retake packet photo"}</span>
                          </> : scaleButtonCapture || busy ? (
                            <span className="actionHint"><StatusLabel tone={busy ? "working" : "neutral"}>
                              {busy ? "Checking packet…" : "Use the scale button to capture tare"}
                            </StatusLabel></span>
                          ) : (
                            <button className="primary" onClick={() => captureTare()} disabled={!cameraReady || !live.scale?.connected}
                              title="Capture tare weight and scan the packet"><Icon name="capture" />{`Capture ${tareMode} tare`}</button>
                          )}
                        </div>
                      )}
                      {assignedTare && tareAccepted && (
                        <div className="stationCaptureActions">
                          <IconButton name="reconnect" label="Retake packet photo" className="secondaryTool" disabled={busy} onClick={() => {
                            setTareCapture(null);
                            setError("");
                            setMessage("Capture the packet again with its label visible.");
                          }} />
                          <button type="button" className="primary confirmAction" title="Confirm tare evidence and upload it to LOS" disabled={busy} onClick={confirmTareUpload}>
                            <Icon name="check" />{busy ? "Confirming upload…" : "Confirm upload"}
                          </button>
                        </div>
                      )}
                    </section>
                    {tareCapture && (
                      <section className="tareEvidence" aria-label="Tare capture evidence">
                        <ResultImage src={tareCapture.media?.evidence} alt={`${tareMode} tare packet`} label="Captured packet" />
                        <div className="tarePacketDetails">
                          {!tareAccepted && <span>Packet <strong>{tareCapture.result?.packet?.packet_number || "Not read"}</strong></span>}
                          {tareCapture.result?.packet?.printed_packet_number !== undefined && (
                            <span>Printed packet <strong>{tareCapture.result?.packet?.printed_packet_number || "Not read"}</strong></span>
                          )}
                          <span>{tareCapture.result?.packet?.model === "fedbank" ? "QR code" : "Barcode"} <strong>{tareCapture.result?.packet?.barcode || "Not read"}</strong></span>
                          <span>Captured <CaptureTime value={tareCapture.captured_at} />
                            {!tareAccepted && typeof tareCapture.weight_g === "number" && ` · ${tareCapture.weight_g.toFixed(weightPrecision)} g`}
                          </span>
                          {tareAccepted && <span>{tareCapture.packet_verification}</span>}
                          {(tareCapture.media?.result_image || tareAccepted) && (
                            <details className="tareExports">
                              <summary title="Show the available capture files">Capture files</summary>
                              {tareCapture.media?.result_image && (
                                <IconLink name="download" label="Download capture image" className="secondaryTool" href={`${tareCapture.media.result_image}?download=true`} />
                              )}
                              {tareAccepted && <PdfActions url={`/api/sessions/${tareSession.id}/report.pdf`} />}
                            </details>
                          )}
                        </div>
                      </section>
                    )}
                  </>
                )}
              </>
            )}
          </div>

          </div>
          <div className="messageBar" role="status">
            {standalone ? message : los?.phase === "capturing" && showWorkflow ? message : los?.message || "Connecting to station…"}
          </div>
          {los?.phase === "capturing" && showWorkflow && los.message.startsWith("EMBSYS LOS") && (
            <div className="errorBar" role="status">{los.message}</div>
          )}
          {error && <div className="errorBar" role="alert">{error}</div>}
        </aside>
      </main>
      <footer aria-label="Station clock">{liveDate} · {liveTime}</footer>
    </div>
  );
}
