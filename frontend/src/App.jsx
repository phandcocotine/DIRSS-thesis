import { Navigate, Route, Routes } from "react-router-dom";

import { isAuthenticated, isSuperAdmin } from "./auth/currentUser.js";
import AppShell from "./components/layout/AppShell.jsx";
import CaseDetailsPage from "./pages/CaseDetailsPage.jsx";
import DashboardPage from "./pages/DashboardPage.jsx";
import InterviewSetupPage from "./pages/InterviewSetupPage.jsx";
import LiveInterviewPage from "./pages/LiveInterviewPage.jsx";
import LoginIntroWrapper from "./pages/LoginIntroWrapper.jsx";
import PostSessionAnalyticsPage from "./pages/PostSessionAnalyticsPage.jsx";
import UserManagementPage from "./pages/UserManagementPage.jsx";

function RequireAuth({ children }) {
  const authenticated = isAuthenticated();
  return authenticated ? children : <Navigate to="/login" replace />;
}

function RequireSuperAdmin({ children }) {
  const authenticated = isAuthenticated();
  if (!authenticated) return <Navigate to="/login" replace />;
  return isSuperAdmin() ? children : <StaffRestrictedPage />;
}

function StaffRestrictedPage() {
  return (
    <AppShell>
      <h1 className="page-title">ACCESS LIMITED</h1>
      <section className="figma-card">
        <h2>LIVE SESSION CAPTURE</h2>
        <p>Live session setup and capture are available to super administrators only.</p>
        <p>Staff accounts can create cases, create sessions, and view completed post-session reviews.</p>
      </section>
    </AppShell>
  );
}

export default function App() {
  return (
    <Routes>
      <Route path="/" element={<Navigate to="/login" replace />} />
      <Route path="/login" element={<LoginIntroWrapper />} />
      <Route path="/dashboard" element={<RequireAuth><DashboardPage /></RequireAuth>} />
      <Route path="/cases/:caseId" element={<RequireAuth><CaseDetailsPage /></RequireAuth>} />
      <Route
        path="/interview/setup/:caseId"
        element={<RequireSuperAdmin><InterviewSetupPage /></RequireSuperAdmin>}
      />
      <Route
        path="/interview/live/:sessionId"
        element={<RequireSuperAdmin><LiveInterviewPage /></RequireSuperAdmin>}
      />
      <Route
        path="/sessions/:sessionId/post-session"
        element={<RequireAuth><PostSessionAnalyticsPage /></RequireAuth>}
      />
      <Route path="/users" element={<RequireSuperAdmin><UserManagementPage /></RequireSuperAdmin>} />
    </Routes>
  );
}
