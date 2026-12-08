"""Interactive demo using the same policy state and evaluator as the web UI."""
from core.context import read_task
from demo.runner import DemoSession


HELP = """Commands
  eval                    Run one episode with the current settings
  caps                    Show settings and the selected policy
  source archive|live     Use saved policies or trusted generated Python
  buffer first|full       Show one box or the configured full buffer
  unstack off|on          Disable or enable removal actions
  physics rigid|soft      Select the contact model
  observations on|off     Expose or hide extra contact fields
  gen <feedback>          Revise live code, or queue feedback until evaluation
  save <name>             Archive live code for run.py and evaluate.py
  reset                   Clear generated policy and feedback
  help | quit
Changing settings clears live revisions. Live Python runs in this process."""


def run_demo_loop(args):
    session = DemoSession(task=read_task(args), soft=args.soft,
                          expose_physics_obs=not args.no_physics_obs)
    print(HELP)
    while True:
        try:
            line = input("[demo]> ").strip()
        except EOFError:
            return
        if not line:
            continue
        command, _, value = line.partition(" ")
        command, value = command.lower(), value.strip()
        try:
            if command in ("quit", "q", "exit"):
                return
            if command in ("help", "h", "?"):
                print(HELP)
            elif command in session.choices or command == "caps":
                if command != "caps":
                    session.set_capability(command, value.lower())
                print(session.capabilities())
            elif command == "reset":
                session.reset()
                print("Policy and feedback cleared.")
            elif command == "gen":
                print(f"Revision {session.revise(value)}.")
            elif command == "save":
                print(f"Saved {session.save(value)}")
            elif command == "eval":
                row = session.evaluate(seed=args.seed, max_steps=args.max_steps, video=not args.no_video)
                print(f"[Result] actual={row.actual_policy} scored={row.scored} util={row.util:.6f} "
                      f"n_boxes={row.n_boxes} removals={row.removals} term={row.term} "
                      f"fallback={row.fallback_reason or 'none'}")
                if row.error:
                    print(f"[Error] {row.error}")
            else:
                print("Unknown command. Type help.")
        except (ValueError, RuntimeError, OSError) as exc:
            print(f"[Error] {exc}")
