import TopNav from "./TopNav.jsx";

export default function AppShell({ children }) {
  return (
    <div className="app-shell figma-shell">
      <TopNav />
      <main className="page">{children}</main>
    </div>
  );
}
