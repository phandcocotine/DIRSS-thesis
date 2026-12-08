import { useState } from "react";

export default function PasswordInput({ autoComplete = "new-password", ...props }) {
  const [visible, setVisible] = useState(false);
  return (
    <div className="password-input-row">
      <input {...props} autoComplete={autoComplete} type={visible ? "text" : "password"} />
      <button type="button" className="table-action" aria-controls={props.id}
        onClick={() => setVisible(!visible)}>
        {visible ? "Hide password" : "Show password"}
      </button>
    </div>
  );
}
