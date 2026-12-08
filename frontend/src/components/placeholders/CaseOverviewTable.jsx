import { Link } from "react-router-dom";

export default function CaseOverviewTable({ cases, LinkComponent = Link }) {
  return (
    <div className="figma-table-wrap">
      <table className="figma-table">
        <thead>
          <tr>
            <th>CASE ID</th>
            <th>STUDENT</th>
            <th>STUDENT ID</th>
            <th>CASE STATUS</th>
            <th>OPEN</th>
          </tr>
        </thead>
        <tbody>
          {cases.length === 0 && (
            <tr>
              <td colSpan="5">No cases match this view. Try changing “Show” or clearing the search.</td>
            </tr>
          )}
          {cases.map((caseRecord) => {
            const caseId = caseRecord.case_id ?? caseRecord.caseId;
            const status = caseRecord.status ?? "unknown";
            return (
              <tr key={caseId}>
                <td>{caseId}</td>
                <td>{caseRecord.student_name ?? caseRecord.studentName}</td>
                <td>{caseRecord.student_id ?? caseRecord.studentId}</td>
                <td className={status === "active" ? "status-active" : "status-muted"}>
                  {String(status).replace("_", " ").toUpperCase()}
                </td>
                <td>
                  <LinkComponent className="table-link" to={`/cases/${caseId}`}>
                    OPEN CASE
                  </LinkComponent>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
