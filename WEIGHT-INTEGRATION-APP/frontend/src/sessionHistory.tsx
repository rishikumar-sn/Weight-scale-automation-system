import { useEffect, useRef, useState } from "react";

export type TareMode = "pledge" | "release";

export type SessionRow = {
  id: number;
  session_id: string;
  los_loan_id?: string | null;
  initiated_at: string;
  declared_piece_count?: number | null;
  jewellery_completed_at: string | null;
  pledge_at?: string | null;
  release_at?: string | null;
  packet_number?: string | null;
  last_capture_at?: string | null;
};

const resultImages = [
  ["dimensions", "Dimensions"],
  ["beads", "Bead analysis"],
  ["stones", "Stone analysis"],
] as const;

type AnalysisImages = Partial<Record<typeof resultImages[number][0], string | null>>;

type CaptureMedia = AnalysisImages & {
  original: string | null;
  evidence: string | null;
  result_image: string | null;
  video?: string | null;
  before_placement?: string | null;
  items: AnalysisImages[];
};

type Evidence = {
  id: string;
  captured_at: string;
  piece_count: number | null;
  weight_g: number | null;
  packet_number: string | null;
  photo_only: boolean;
  additional_group: boolean;
  jewel_number: number | null;
  label: string | null;
  has_warnings: boolean;
  pre_placement_check?: { weight_g?: number | null; testbed_clear?: boolean | null; detected_objects?: string[] } | null;
  live_detections?: { hands?: number; foreign_objects?: number; foreign_confirmation_seconds?: number;
    foreign_check_available?: boolean; hand_tracking?: string; hand_testbed_seconds?: number; recording_error?: string } | null;
  media: CaptureMedia | null;
};

function SessionVerification({ capture }: { capture: Evidence }) {
  const observations = capture.live_detections;
  const placement = capture.pre_placement_check;
  if (!observations && !placement && !capture.media?.video) return null;
  const hands = observations?.hands || 0;
  const foreign = observations?.foreign_objects || 0;
  const verified = observations?.foreign_confirmation_seconds && observations?.foreign_check_available;
  const objects = placement?.detected_objects || [];
  const seconds = observations?.hand_testbed_seconds || 0;
  return <div className="sessionReview">
    <strong>Session verification</strong>
    <p>{placement?.testbed_clear === true ? "The pre-placement image showed an empty testbed."
      : placement?.testbed_clear === false && objects.length ? `The pre-placement image indicated material on the testbed (${objects.join(", ")}).`
      : placement?.testbed_clear === false ? "The pre-placement image was flagged for possible material."
      : "The testbed condition at session start could not be verified."}</p>
    {typeof placement?.weight_g === "number" && <p>Starting weight {placement.weight_g.toFixed(3)} g.</p>}
    {observations && <p>{observations.hand_tracking === "ready" ? `Hand entries: ${hands}.` : "Hand tracking unavailable."}{" "}
      {verified ? `Foreign objects confirmed: ${foreign}.` : "Video verification unavailable."}</p>}
    {verified && foreign > 0 && <p className="itemWarning">A foreign object remained visible after the hand left. Review the capture video.</p>}
    {hands >= 2 && <p className="itemWarning">Hands entered the testbed area multiple times.</p>}
    {hands < 2 && seconds >= 3 && <p className="itemWarning">A hand remained over the testbed for {seconds.toFixed(1)} seconds.</p>}
    {capture.media?.before_placement && <a href={capture.media.before_placement} target="_blank" rel="noreferrer">View pre-placement image</a>}
    {capture.media?.video
      ? <a href={capture.media.video} target="_blank" rel="noreferrer">Watch capture video</a>
      : <p>{observations?.recording_error || "No session video was recorded."}</p>}
  </div>;
}

export type SessionDetail = SessionRow & {
  captures: Evidence[];
  pledge: Evidence[];
  release: Evidence[];
  pending_capture: Record<string, any> | null;
  processing_count: number;
  individual_count: number;
  confirmed_individual_count: number;
  group_capture_ready: boolean;
  failed_captures: { id: string; captured_at: string; reason: string }[];
};

type PreviousReport = { id: string; captured_at: string; label: string | null; weight_g: number | null };

export async function requestJson(url: string, init?: RequestInit) {
  const response = await fetch(url, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    const detail = payload.detail;
    throw new Error(typeof detail === "string" ? detail : detail?.[0]?.msg || "The request could not be completed.");
  }
  return response.json();
}

const captureDateFormat = new Intl.DateTimeFormat("en-GB", {
  day: "numeric", month: "short", year: "numeric", timeZone: "UTC",
});
const captureClockFormat = new Intl.DateTimeFormat("en-US", {
  hour: "numeric", minute: "2-digit", second: "2-digit", hour12: true, timeZone: "UTC",
});

export function CaptureTime({ value }: { value: string }) {
  const timestamp = value.replace(" ", "T");
  const recordedTime = timestamp.match(/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}/)?.[0];
  if (!recordedTime) return <time dateTime={timestamp}>{value}</time>;

  // Display the station's recorded clock time for operators in any browser time zone.
  const displayTime = new Date(`${recordedTime}Z`);
  if (Number.isNaN(displayTime.getTime())) return <time dateTime={timestamp}>{value}</time>;
  return (
    <time className="captureTime" dateTime={timestamp}>
      {captureDateFormat.format(displayTime)} <span className="captureClock">{captureClockFormat.format(displayTime)}</span>
    </time>
  );
}

export function PdfActions({ url }: { url: string }) {
  return (
    <div className="sessionActions">
      <a className="secondary linkButton" href={url} target="_blank" rel="noreferrer">View PDF</a>
      <a className="secondary linkButton" href={url + "?download=true"}>Download PDF</a>
    </div>
  );
}

const PAGE_SIZE = 12;

export function SessionHistory({ mode, loanId, refresh = 0, disabled = false, onSelect }: {
  mode: "reports" | TareMode;
  loanId?: string;
  refresh?: number;
  disabled?: boolean;
  onSelect?: (session: SessionRow) => void;
}) {
  const [previous, setPrevious] = useState(false);
  const [query, setQuery] = useState("");
  const [page, setPage] = useState(0);
  const [records, setRecords] = useState<SessionRow[] | PreviousReport[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const reporting = mode === "reports";
  const browsing = reporting && !loanId;
  const historical = browsing && previous;
  const eligible = mode === "pledge" || mode === "release" ? mode : null;

  useEffect(() => {
    const controller = new AbortController();
    const params = new URLSearchParams({
      offset: String(page * PAGE_SIZE), limit: loanId ? "1" : String(PAGE_SIZE + 1),
    });
    if (loanId) params.set("loan_id", loanId);
    if (browsing) params.set("q", query.trim());
    if (eligible) params.set("eligible", eligible);
    setLoading(true);
    setError("");
    requestJson(`${historical ? "/api/reports/previous" : "/api/sessions"}?${params}`, {
      signal: controller.signal, cache: "no-store",
    }).then(data => {
      if (!controller.signal.aborted) setRecords(data);
    }).catch((reason: Error) => {
      if (!controller.signal.aborted) setError(reason.message);
    }).finally(() => {
      if (!controller.signal.aborted) setLoading(false);
    });
    return () => controller.abort();
  }, [historical, query, page, eligible, browsing, loanId, refresh, retry]);

  return (
    <section className="sessionHistory" aria-busy={loading}>
      {browsing && (
        <div className="tareModeButtons" role="group" aria-label="Report type">
          <button className={!previous ? "selected" : ""} onClick={() => { setPrevious(false); setQuery(""); setPage(0); }}>Recent sessions</button>
          <button className={previous ? "selected" : ""} onClick={() => { setPrevious(true); setQuery(""); setPage(0); }}>Previous reports</button>
        </div>
      )}
      {browsing && <label className="sessionField">
        <span>{historical ? "Search by capture ID or jewel type" : "Search by loan ID, session ID or packet number"}</span>
        <input type="search" value={query} maxLength={100} onChange={event => { setQuery(event.target.value); setPage(0); }} />
      </label>}
      {loading ? <p role="status">Loading…</p> : error ? (
        <div role="alert"><p>{error}</p><button className="secondary" onClick={() => setRetry(retry + 1)}>Retry</button></div>
      ) : (
        <>
          {records.length === 0 && <p role="status">{loanId ? `No report found for loan ${loanId}.` : (
            eligible && !query ? `No sessions are eligible for ${eligible} tare.` : "No matching records."
          )}</p>}
          {records.length > 0 && (
            <ul className="sessionRows">
              {records.slice(0, PAGE_SIZE).map(record => (
                <li key={record.id}>
                  {"session_id" in record ? (
                    <>
                      <div>
                        <strong>{record.los_loan_id ?? record.session_id}</strong>
                        <span>Started <CaptureTime value={record.initiated_at} /></span>
                        {record.last_capture_at && <span className="latestCapture">Latest capture <CaptureTime value={record.last_capture_at} /></span>}
                        <span>Jewellery {record.jewellery_completed_at ? "complete" : "in progress"} · Pledge {record.pledge_at ? "saved" : "pending"} · Release {record.release_at ? "saved" : "pending"}</span>
                        {record.packet_number && <span>Packet {record.packet_number}</span>}
                      </div>
                      {reporting ? <PdfActions url={`/api/sessions/${record.id}/report.pdf`} /> : (
                        <button type="button" className="secondary" disabled={disabled} onClick={() => onSelect?.(record)}>
                          Select session
                        </button>
                      )}
                    </>
                  ) : (
                    <>
                      <div>
                        <strong>{record.label || "Capture report"}</strong>
                        <CaptureTime value={record.captured_at} />
                        <span>{record.id}</span>
                      </div>
                      <PdfActions url={`/api/captures/${record.id}/report.pdf`} />
                    </>
                  )}
                </li>
              ))}
            </ul>
          )}
          {(page > 0 || records.length > PAGE_SIZE) && (
            <div className="sessionActions">
              <button className="secondary" disabled={page === 0} onClick={() => setPage(page - 1)}>Previous</button>
              <button className="secondary" disabled={records.length <= PAGE_SIZE} onClick={() => setPage(page + 1)}>Next</button>
            </div>
          )}
        </>
      )}
    </section>
  );
}

export function SessionProgress({ session, disabled, onRemove }: {
  session: SessionDetail;
  disabled: boolean;
  onRemove: (id: string) => void;
}) {
  return (
    <>
      {session.failed_captures.length > 0 && (
        <div role="alert">
          <p>Remove failed captures and retake them as needed.</p>
          <ul className="sessionRows">
            {session.failed_captures.map(record => (
              <li key={record.id}>
                <div><CaptureTime value={record.captured_at} /><span>{record.reason}</span></div>
                <button type="button" className="textButton" disabled={disabled} onClick={() => onRemove(record.id)}>Remove failed capture</button>
              </li>
            ))}
          </ul>
        </div>
      )}
      <details className="sessionProgress">
        <summary>{session.captures.length} saved {session.captures.length === 1 ? "capture" : "captures"}</summary>
        <ul className="sessionRows">
          {session.captures.map(record => (
            <li key={record.id}>
              <div>
                <strong>{record.additional_group ? "Group photo" : `J${record.jewel_number}`}</strong>
                <CaptureTime value={record.captured_at} />
                <span>{record.additional_group ? "Combined weight" : "Individual weight"} · {formatWeight(record.weight_g)}</span>
              </div>
              <button type="button" className="textButton" disabled={disabled} onClick={() => onRemove(record.id)}>Remove</button>
            </li>
          ))}
        </ul>
      </details>
    </>
  );
}

function formatWeight(value: number | null) {
  return value == null ? "Unavailable" : `${value.toFixed(3)} g`;
}

export function SessionResults({ session }: { session: SessionDetail }) {
  const captures = session.captures.filter(record => !record.additional_group);
  const groups = session.captures.filter(record => record.additional_group);
  const weighed = captures.filter(record => record.weight_g != null);
  const weight = weighed.length > 0 ? weighed.reduce((total, record) => total + (record.weight_g ?? 0), 0) : null;
  const resultsHeading = useRef<HTMLHeadingElement>(null);

  useEffect(() => {
    if (groups.length || !resultsHeading.current) return;
    resultsHeading.current.focus({ preventScroll: true });
    resultsHeading.current.scrollIntoView({ block: "start" });
  }, [session.id, groups.length]);

  return (
    <section className="sessionResults">
      <h2 ref={resultsHeading} tabIndex={-1}>Session results</h2>
      {session.jewellery_completed_at && (
        <p className="sessionFinished">Finished <CaptureTime value={session.jewellery_completed_at} /></p>
      )}
      <dl className="sessionSummary">
        <div><dt>Individual jewels</dt><dd>{captures.length}</dd></div>
        <div><dt>Total individual weight</dt><dd>{formatWeight(weight)}</dd></div>
        {groups.length > 0 && <div><dt>Group photos</dt><dd>{groups.length}</dd></div>}
      </dl>
      <PdfActions url={`/api/sessions/${session.id}/report.pdf`} />
      {[...session.pledge, ...session.release].filter(record => record.media?.video).map(record => (
        <section className="sessionReview" key={record.id}>
          <strong>Packet tare · {record.packet_number}</strong>
          <p>{formatWeight(record.weight_g)} · <CaptureTime value={record.captured_at} /></p>
          <a href={record.media!.video!} target="_blank" rel="noreferrer">Watch tare video</a>
        </section>
      ))}
      {groups.length > 0 && (
        <section className="sessionGroupPhotos" aria-label="Group photos">
          <h3>Group photos</h3>
          {groups.map((record, index) => (
            <figure className="sessionGroupPhoto" key={record.id}>
              <figcaption>
                <strong>Group photo {index + 1}</strong>
                {record.piece_count != null && <span>{record.piece_count} {record.piece_count === 1 ? "jewel" : "jewels"}</span>}
                <span>Combined weight {formatWeight(record.weight_g)}</span>
                <CaptureTime value={record.captured_at} />
              </figcaption>
              <SessionVerification capture={record} />
              {record.media?.result_image && (
                <img src={record.media.result_image} alt={`Group photo ${index + 1} with capture summary`}
                  loading={index === 0 ? "eager" : "lazy"} decoding="async" />
              )}
            </figure>
          ))}
        </section>
      )}
      <section className="itemResults sessionJewelResults" aria-labelledby="individual-jewel-details">
        <h3 id="individual-jewel-details">Individual jewellery details</h3>
        {captures.map(record => {
          const reference = `J${record.jewel_number}`;
          const media = record.media;
          const item = media?.items?.[0];
          const photo = media?.original;
          return (
            <section className="itemResultCard" key={record.id}>
              <div className="itemResultHeader">
                <span className="itemNumber">{reference}</span>
                <div>
                  <h4>{record.label || "Jewellery"}</h4>
                  <p>{formatWeight(record.weight_g)} · <CaptureTime value={record.captured_at} /></p>
                  {record.has_warnings && <small>Analysis completed with warnings</small>}
                </div>
              </div>
              <SessionVerification capture={record} />
              <div className="sessionImageGrid">
                {photo && <figure><figcaption>Jewel photo</figcaption><img src={photo} alt={`${reference} jewel photo`} loading="lazy" decoding="async" /></figure>}
                {resultImages.map(([key, label]) => {
                  const image = item?.[key] || media?.[key];
                  return image && (
                    <figure key={key}>
                      <figcaption>{label}</figcaption>
                      <img src={image} alt={`${reference} ${label.toLowerCase()}`} loading="lazy" decoding="async" />
                    </figure>
                  );
                })}
              </div>
            </section>
          );
        })}
      </section>
    </section>
  );
}

export function ReportsPage() {
  const params = new URLSearchParams(window.location.search);
  const loanId = params.get("los_loan_id")?.trim() || params.get("loan_id")?.trim() || params.get("loanId")?.trim();
  return (
    <div className="appShell">
      <header className="topbar">
        <div className="brandBlock">
          <img src="/brand/company" alt="EMBSYS" className="companyLogo" />
          <div className="brandDivider" />
          <h1>Reports</h1>
        </div>
        <a className="headerLink" href="/">Jewellery Capture</a>
      </header>
      <main className="workspace reportsWorkspace">
        <div className="controlCard">
          <div className="stepBody">
            {loanId && <a className="secondary linkButton" href="/reports">All reports</a>}
            <SessionHistory mode="reports" loanId={loanId} />
          </div>
        </div>
      </main>
    </div>
  );
}
