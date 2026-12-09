import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import { ReportsPage } from "./sessionHistory";
import "./styles.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    {window.location.pathname.replace(/\/$/, "") === "/reports" ? <ReportsPage /> : <App />}
  </React.StrictMode>,
);

