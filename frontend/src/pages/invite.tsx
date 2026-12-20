import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Link, useLocation, useNavigate, useSearchParams } from "react-router";
import { api, isLoggedIn, type Workspace } from "../api";
import { keys } from "../queries";

// The link in an invitation email: /invite?token=...
export function AcceptInvite() {
  const [params] = useSearchParams();
  const location = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const token = params.get("token") ?? "";
  const accept = useMutation({
    mutationFn: () => api<Workspace>("/invites/accept", { method: "POST", json: { token } }),
    onSuccess: (workspace) => {
      queryClient.invalidateQueries({ queryKey: keys.workspaces });
      navigate(`/w/${workspace.id}`);
    },
  });
  const here = encodeURIComponent(location.pathname + location.search);

  return (
    <div className="card narrow">
      <h1>Workspace invitation</h1>
      {!token && <p className="error">This link has no invitation token.</p>}
      {token && !isLoggedIn() && (
        <>
          <p>Log in with the email address the invitation was sent to, then accept it.</p>
          <p>
            <Link to={`/login?next=${here}`}>Log in</Link> or{" "}
            <Link to="/register">create an account</Link> first (then open this link again).
          </p>
        </>
      )}
      {token && isLoggedIn() && (
        <>
          <p>You were invited to join a workspace.</p>
          <button onClick={() => accept.mutate()} disabled={accept.isPending}>
            {accept.isPending ? "Joining…" : "Accept invitation"}
          </button>
          {accept.error && <p className="error">{accept.error.message}</p>}
        </>
      )}
    </div>
  );
}
