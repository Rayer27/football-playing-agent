import math

from pyrusgeom.angle_deg import AngleDeg
from pyrusgeom.geom_2d import Vector2D
from src.student.interface import StarterAgent, Action, Tools, note

INFINITY = float("inf")


def clamp(value, low, high):
    return max(low, min(high, value))


def angle_between(angle_a, angle_b):
    # Absolute difference of two angles in degrees, between 0 and 180.
    return abs((angle_a - angle_b + 180.0) % 360.0 - 180.0)


def sigmoid(z):
    if z < -30.0:
        return 0.0
    if z > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def all_orderings(items):
    # Generate permutation for our players to be assigned roles when ball is not in our possession
    if not items:
        yield ()
        return
    for i, first in enumerate(items):
        for rest in all_orderings(items[:i] + items[i + 1:]):
            yield (first,) + rest


class PlayerState:

    __slots__ = ("uniform_number", "position", "x", "y", "vel_x", "vel_y",
                 "speed", "body_direction", "ball_reach_steps", "is_goalie")

    def __init__(self, player, is_goalie):
        self.uniform_number = player.uniform_number
        self.position = player.position
        self.x, self.y = player.position.x(), player.position.y()
        self.vel_x, self.vel_y = player.velocity.x(), player.velocity.y()
        self.speed = math.hypot(self.vel_x, self.vel_y)
        self.body_direction = player.body_direction
        self.ball_reach_steps = player.ball_reach_steps
        self.is_goalie = is_goalie


class WorldSnapshot:
    # All the info one decision needs from agent.wm, read once per cycle.
    # Coordinates are from our point of view: our goal is at x = -52.5.

    def __init__(self, wm, pitch_half_length=52.5):
        self.cycle = wm.cycle
        self.ball_x, self.ball_y = wm.ball.position.x(), wm.ball.position.y()
        self.ball_vel_x = wm.ball.velocity.x()
        self.ball_vel_y = wm.ball.velocity.y()
        self.ball_speed = math.hypot(self.ball_vel_x, self.ball_vel_y)
        self.me = PlayerState(wm.self, wm.self.uniform_number == wm.our_goalie_uniform_number)
        mates = [PlayerState(t, t.uniform_number == wm.our_goalie_uniform_number)
                 for t in wm.teammates if t.uniform_number > 0]
        self.teammates = [m for m in mates if not m.is_goalie]   # field players
        self.opponents = [PlayerState(o, o.uniform_number == wm.their_goalie_uniform_number)
                          for o in wm.opponents if o.uniform_number > 0]
        # if their goalie is not flagged, take the opponent standing in front of their goal
        if self.opponents and not any(o.is_goalie for o in self.opponents):
            keeper = min(self.opponents, key=lambda o: math.hypot(pitch_half_length - o.x, o.y))
            if math.hypot(pitch_half_length - keeper.x, keeper.y) < 12.0:
                keeper.is_goalie = True
        self.field_opponents = [o for o in self.opponents if not o.is_goalie]
        self.offside_line_x = wm.offside_line_x
        # teammates we may pass to: everyone not standing in an offside position
        self.receivers = [m for m in self.teammates
                          if m.x < self.offside_line_x - 0.3 or m.x < 0.0]
        nearest_opponent = min((math.hypot(o.x - self.ball_x, o.y - self.ball_y)
                                for o in self.opponents), default=99.0)
        # a dead ball (set play) : ball not moving and opponents kept 9.15 m away
        self.dead_ball = self.ball_speed < 1e-4 and nearest_opponent >= 8.0
        self.kick_off = (self.dead_ball and abs(self.ball_x) < 0.5 and abs(self.ball_y) < 0.5)


class CandidateAction:
    # One action we could take with the ball (a child of the MAX node).

    __slots__ = ("kind", "target_x", "target_y", "ordering_value",
                 "first_speed", "arrive_in", "extra_kick_cycles", "risk_margin",
                 "committed")

    def __init__(self, kind, target_x, target_y, ordering_value,
                 first_speed=0.0, arrive_in=1, risk_margin=0.0):
        self.kind = kind                      # shoot/pass/through/dribble/hold/clear
        self.target_x, self.target_y = target_x, target_y
        self.ordering_value = ordering_value  # Eval of the target, for move ordering
        self.first_speed = first_speed        # ball speed right after the kick
        self.arrive_in = arrive_in            # cycles until the ball arrives (kick())
        self.extra_kick_cycles = 0            # cycles lost if one touch is not enough
        self.risk_margin = risk_margin        # extra cycles of safety we demand
        self.committed = False                # continues last cycle's plan


class Agent1(StarterAgent):
    # Evaluation function: Eval(s) = sum_i weight_i * feature_i(s)
    WEIGHT_HAVE_BALL = 0.5         # feature = 1 when we have the ball
    WEIGHT_PROGRESS = 1.15         # closeness of the ball to their goal
    WEIGHT_SHOOTING_CHANCE = 1.4   # how much of their goal can be shot at
    WEIGHT_LINE_BREAK = 0.35       # share of their field players already behind the ball
    WEIGHT_PRESSURE = 0.4          # how close the nearest opponent is
    WEIGHT_TOUCHLINE = 0.25        # stuck near the touch line
    WEIGHT_LOST_BALL = 0.35        # feature = 1 when they have the ball
    WEIGHT_DANGER = 2.6            # (closeness of their ball to our goal) ^ 2
    GOAL_UTILITY = 7.0             # value of a goal (a terminal state); was 4.0
    HOLD_COST = 0.06               # cost of holding; grows while we keep holding
    # kick() may take up to 3 touches and dribble() several cycles; re-planning
    # from scratch every cycle abandoned them half way (seen on the real server:
    # 20 touches on the same spot). Finishing last cycle's plan earns a bonus.
    COMMIT_BONUS = 0.15
    # Phase 1 subtracted 1 m per cycle of travel from the nearest opponent's
    # distance, so every dribble/long pass looked 'under pressure' even though
    # the MIN node already models the interception. We now cap that.
    PRESSURE_CLOSING = 0.6
    PRESSURE_HORIZON = 4.0

    # Shot model: P(goal) = sigmoid(a*goalie_margin + b*field_margin + c), margins in
    # cycles (time the defender needs to reach the ball path minus the time the
    # ball needs). Logistic fit on the 188 shots of the phase-1 replays.
    SHOT_W_GOALIE = 1.10
    SHOT_W_FIELD = 0.45
    SHOT_BIAS = 1.92
    SHOT_MARGIN_CLIP = 6.0
    GOALIE_CATCH_DIST = 1.3

    KICK_NOISE = 0.025
    DUEL_MARGIN = 1.0

    PLAYER_SPEED_MAX = 1.0
    DRIBBLE_SPEED = 0.8
    OPPONENT_DRIBBLE_SPEED = 0.8   # measured from FULL's touchline runs (~0.83 m/cycle)

    # action generation as per StarterAgent
    SHOOT_RANGE = 30.0
    SELF_PASS_ARRIVAL = 0.4        # ball speed when it reaches the self-pass target
    SELF_PASS_RISK = 1.0           # extra cycles of margin demanded over the opponents
    LEAD_PASS_RISK = 0.5           # receiver must read a pass that is not played to his feet
    DRIBBLE_DISTS = (3.5, 7.0)

    #  defensive probabilities
    TACKLE_PROB = 0.75
    TACKLE_PROB_NEAR_GOAL = 0.55
    TACKLE_FAIL_COST = 0.15        # we are frozen for 10 cycles after a tackle
    TACKLE_FREEZE = 10
    GOAL_COVER_DIST = 32.0
    LATE_PRESS_CYCLES = 6
    SAFETY_GAP = 14.0              # last man stays this far behind our ball holder          # presser needs longer than this -> drop a goal cover

    BOLD_WEIGHT_PROGRESS = 1.5
    BOLD_WEIGHT_PRESSURE = 0.33

    def __init__(self):
        super().__init__()
        self.server_params_read = False
        self.consecutive_holds, self.last_on_ball_cycle = 0, -10
        self.previous_support_target, self.previous_support_cycle = None, -10
        self.opponent_threat, self.cycles_seen = 0.0, 0
        self.last_plan, self.last_plan_cycle = None, -10

    # world model
    def read_server_params(self, agent):
        if self.server_params_read:
            return
        sp = agent.server_params
        self.PITCH_HALF_LENGTH = sp.pitch_half_length
        self.PITCH_HALF_WIDTH = sp.pitch_half_width
        self.GOAL_HALF_WIDTH = sp.goal_width / 2.0
        self.BALL_DECAY = sp.ball_decay
        self.BALL_SPEED_MAX = sp.ball_speed_max
        self.STAMINA_MAX = sp.stamina_max
        self.THEIR_PENALTY_LINE_X = sp.pitch_half_length - sp.penalty_area_length
        self.PENALTY_AREA_HALF_WIDTH = sp.penalty_area_half_width
        self.server_params_read = True

    def read_world(self, agent):
        self.read_server_params(agent)
        world = WorldSnapshot(agent.wm, self.PITCH_HALF_LENGTH)
        self.update_opponent_model(agent, world)
        return world

    def update_opponent_model(self, agent, world):
        # update the opponents play style play bold against weaker opponets
        self.cycles_seen += 1
        threatening = (agent.wm.kickable_opponent_existance and
                       world.ball_x < -self.PITCH_HALF_LENGTH + 22.5)
        self.opponent_threat = 0.995 * self.opponent_threat + (1.0 if threatening else 0.0)
        bold = self.cycles_seen >= 200 and self.opponent_threat < 2.0
        defaults = type(self)
        self.WEIGHT_PROGRESS = (defaults.BOLD_WEIGHT_PROGRESS if bold
                                else defaults.WEIGHT_PROGRESS)
        self.WEIGHT_PRESSURE = (defaults.BOLD_WEIGHT_PRESSURE if bold
                                else defaults.WEIGHT_PRESSURE)

    #  movement and ball physics
    def cycles_to_reach_point(self, player, x, y, control_dist):

        start_x, start_y = player.x + player.vel_x, player.y + player.vel_y
        distance = math.hypot(x - start_x, y - start_y) - control_dist
        if distance <= 0.0:
            return 0.0
        cycles = (distance / self.PLAYER_SPEED_MAX
                  + max(0.0, 1.0 - player.speed / self.PLAYER_SPEED_MAX))
        if distance > 1.0:
            turn = angle_between(math.degrees(math.atan2(y - start_y, x - start_x)),
                                 player.body_direction)
            if turn > 30.0:
                cycles += 1.0 if (turn < 100.0 or player.speed < 0.2) else 2.0
        return cycles

    def control_distance(self, player, x, y, is_ours):
        # How close a player must get to the ball to take it.
        if is_ours:
            return 1.0
        if player.is_goalie and x > self.THEIR_PENALTY_LINE_X \
                and abs(y) < self.PENALTY_AREA_HALF_WIDTH:
            return 1.6                 # Thier goalie has higher chance
        return 1.2                     # Free Kickable area available

    def simulate_ball_path(self, x, y, dir_x, dir_y, speed, wait_cycles=0,
                           max_cycles=30):
        path = [(cycle, x, y) for cycle in range(1, wait_cycles + 1)]
        cycle, ending = wait_cycles, "stop"
        while cycle < max_cycles and speed > 0.12:
            x, y, cycle = x + dir_x * speed, y + dir_y * speed, cycle + 1
            speed *= self.BALL_DECAY
            path.append((cycle, x, y))
            if x > self.PITCH_HALF_LENGTH:
                ending = "goal" if abs(y) < self.GOAL_HALF_WIDTH else "out"
                break
            if x < -self.PITCH_HALF_LENGTH:
                ending = "own_goal" if abs(y) < self.GOAL_HALF_WIDTH + 1.0 else "out"
                break
            if abs(y) > self.PITCH_HALF_WIDTH:
                ending = "out"
                break
        return path, ending

    def first_reach_on_path(self, player, path, ending, is_ours, delay=0):
        # Earliest cycle at which the player can be at the ball on its path critical in interception
        # where: (cycle, x, y), or (INFINITY, None, None) if never.
        for cycle, x, y in path:
            if cycle < delay:
                continue
            control = self.control_distance(player, x, y, is_ours)
            if self.cycles_to_reach_point(player, x, y, control) + delay <= cycle:
                return cycle, x, y
        if ending == "stop" and path:
            cycle, x, y = path[-1]
            control = self.control_distance(player, x, y, is_ours)
            return max(cycle, self.cycles_to_reach_point(player, x, y, control) + delay), x, y
        return INFINITY, None, None

    @staticmethod
    def success_probability(time_margin):
        return clamp((time_margin + 1.0) / 4.0, 0.0, 1.0)

    # evaluation function
    def evaluation_function(self, world, x, y, we_have_ball, after_cycles=0.0):
        if not we_have_ball:
            to_our_goal = math.hypot(x + self.PITCH_HALF_LENGTH, y)
            danger = max(0.0, 1.0 - to_our_goal / 45.0) ** 2
            return -self.WEIGHT_LOST_BALL - self.WEIGHT_DANGER * danger

        dx_to_goal = self.PITCH_HALF_LENGTH - x
        to_their_goal = math.hypot(dx_to_goal, y)
        progress = 1.0 - to_their_goal / self.PITCH_HALF_LENGTH
        # shooting chance: share of the goal mouth in view, within shot range
        shooting_chance = 0.0
        if to_their_goal < 30.0 and dx_to_goal > 0.5:
            view = (math.atan2(self.GOAL_HALF_WIDTH - y, dx_to_goal)
                    - math.atan2(-self.GOAL_HALF_WIDTH - y, dx_to_goal))
            shooting_chance = min(1.0, view / 0.6) * (1.0 - to_their_goal / 30.0)
        nearest_opponent = 99.0
        beaten = 0
        for o in world.opponents:
            d = math.hypot(o.x - x, o.y - y)
            if d < nearest_opponent:
                nearest_opponent = d
            if not o.is_goalie and o.x < x - 1.0:
                beaten += 1
        line_break = beaten / max(1, len(world.field_opponents))
        closing = self.PRESSURE_CLOSING * min(after_cycles, self.PRESSURE_HORIZON)
        pressure = clamp(1.0 - (nearest_opponent - closing) / 6.0, 0.0, 1.0)
        touchline = max(0.0, abs(y) - 25.0) / 9.0
        # stuck at the corner flag: no shot, no angle (we held the ball there for ages)
        if dx_to_goal < 6.0 and abs(y) > self.GOAL_HALF_WIDTH + 5.0:
            touchline += (6.0 - dx_to_goal) / 6.0
        return (self.WEIGHT_HAVE_BALL + self.WEIGHT_PROGRESS * progress
                + self.WEIGHT_SHOOTING_CHANCE * shooting_chance
                + self.WEIGHT_LINE_BREAK * line_break
                - self.WEIGHT_PRESSURE * pressure - self.WEIGHT_TOUCHLINE * touchline)

    def on_ball(self, agent) -> None:
        try:
            world = self.read_world(agent)
            best_action = self.max_value(agent, world)
            if best_action is not None:
                self.perform_action(agent, best_action)
                return
        except Exception as error:            # never leave the player idle
            note(agent, "error", e=str(error)[:100])
        Action.clear(agent)

    def max_value(self, agent, world):
        if world.cycle - self.last_on_ball_cycle > 2:
            self.consecutive_holds = 0
        self.last_on_ball_cycle = world.cycle
        actions = sorted(self.generate_actions(world),
                         key=lambda action: action.ordering_value, reverse=True)
        plan = self.continued_plan(world)
        if plan is not None:
            actions.insert(0, plan)
        allowance_ms = self.decision_time_allowance(agent)
        start_ms = agent.budget.remaining_ms
        best_action, alpha = None, -INFINITY
        for index, action in enumerate(actions):
            if index % 8 == 0 and best_action is not None and \
                    self.is_out_of_time(agent, start_ms, allowance_ms):
                break
            bonus = self.COMMIT_BONUS if action.committed else 0.0
            value = self.min_value(agent, world, action, alpha - bonus) + bonus
            if value > alpha:
                best_action, alpha = action, value
        if best_action is not None and best_action.kind == "hold":
            self.consecutive_holds += 1
        else:
            self.consecutive_holds = 0
        if best_action is not None:
            note(agent, best_action.kind, value=round(alpha, 2),
                 x=round(best_action.target_x, 1), y=round(best_action.target_y, 1))
            if best_action.kind in self.PLAN_KINDS:
                self.last_plan = (best_action.kind, best_action.target_x, best_action.target_y,
                                  best_action.first_speed, best_action.arrive_in,
                                  best_action.risk_margin)
                self.last_plan_cycle = world.cycle
        return best_action

    PLAN_KINDS = ("pass", "through", "selfpass", "shoot", "dribble")

    def continued_plan(self, world):
        """Last cycle's kick/dribble as a candidate, if we still have the ball."""
        if self.last_plan is None or world.cycle - self.last_plan_cycle != 1 or world.dead_ball:
            return None
        kind, x, y, first_speed, arrive_in, risk = self.last_plan
        if kind == "dribble":
            if math.hypot(x - world.ball_x, y - world.ball_y) < 2.0:
                return None
        elif kind != "shoot" and not self.valid_target(world, x, y):
            return None
        action = CandidateAction(kind, x, y, INFINITY, first_speed, arrive_in, risk)
        action.committed = True
        return action

    def decision_time_allowance(self, agent):
        remaining = agent.budget.remaining_ms
        if remaining == INFINITY:
            return 100.0
        return clamp(8.0 * remaining / max(80, 1500 - agent.wm.cycle), 5.0, 200.0)

    def is_out_of_time(self, agent, start_ms, allowance_ms):
        budget = agent.budget
        if budget.decision_remaining_ms < 300.0:
            return True
        return budget.remaining_ms != INFINITY and \
            (start_ms - budget.remaining_ms > allowance_ms or budget.remaining_ms < 500.0)

    #  the MAX node's children
    def generate_actions(self, world):
        # Candidate actions: only a few meaningful targets of each kind.
        ball_x, ball_y = world.ball_x, world.ball_y
        if world.kick_off:
            # kick-off: a safe pass only (phase 1 lost 16 of 35 kick-offs vs FULL)
            actions = []
            for mate in world.receivers:
                self.add_kick_candidates(actions, world, "pass", mate.x, mate.y, (0.8,), 2.0)
            if actions:
                return actions
        own_third = ball_x < -self.PITCH_HALF_LENGTH + 35.0
        risk = 0.7 if own_third else 0.0
        actions = self.shoot(world) + self.pass_(world, risk) + self.through_pass(world, risk)
        if not world.dead_ball:                # a second touch on a set play is a foul
            actions += self.dribble(world) + self.self_pass(world)
            actions.append(CandidateAction("hold", ball_x, ball_y,
                                           self.evaluation_function(world, ball_x, ball_y, True)))
        # clear: a fast kick wide and forward, towards the touch line
        side_y = self.PITCH_HALF_WIDTH + 2.0 if ball_y >= 0 else -self.PITCH_HALF_WIDTH - 2.0
        actions.append(CandidateAction("clear", min(ball_x + 25.0, self.PITCH_HALF_LENGTH - 5.0),
                                       side_y, -1.0, 2.7))
        return actions

    def shoot(self, world):
        to_goal = math.hypot(self.PITCH_HALF_LENGTH - world.ball_x, world.ball_y)
        if to_goal >= self.SHOOT_RANGE or world.ball_x <= 15.0:
            return []
        edge = self.GOAL_HALF_WIDTH - 1.0
        targets_y = [edge * (i / 4.0 - 1.0) for i in range(9)]
        return [CandidateAction("shoot", self.PITCH_HALF_LENGTH + 0.5, y, self.GOAL_UTILITY)
                for y in targets_y]

    def pass_(self, world, risk=0.0):
        actions = []
        for mate in world.receivers:
            self.add_kick_candidates(actions, world, "pass", mate.x + 2.0 * mate.vel_x,
                                     mate.y + 2.0 * mate.vel_y, (0.7, 1.5), risk)
            for point in Tools.points_around(Vector2D(mate.x, mate.y), 3.0, 8):
                self.add_kick_candidates(actions, world, "pass", point.x(), point.y(),
                                         (0.7, 1.5), risk + self.LEAD_PASS_RISK)
            # lead passes into the space in front of the receiver
            for angle in (-35.0, 0.0, 35.0):
                x = mate.x + 6.0 * math.cos(math.radians(angle))
                y = mate.y + 6.0 * math.sin(math.radians(angle))
                self.add_kick_candidates(actions, world, "pass", x, y, (1.0,),
                                         risk + 2.0 * self.LEAD_PASS_RISK)
        return actions

    def through_pass(self, world, risk=0.0):
        actions = []
        for angle in range(-70, 71, 20):
            for distance in (12.0, 20.0, 28.0):
                x = world.ball_x + distance * math.cos(math.radians(angle))
                y = world.ball_y + distance * math.sin(math.radians(angle))
                self.add_kick_candidates(actions, world, "through", x, y, (0.8,), risk)
        return actions

    def self_pass(self, world):
        """Kick-and-run: push the ball 9-17 m into space and run onto it.
        Every baseline team does this (3-5 runs of 25 m+ per game against us);
        phase 1 never did, because the kicker was not counted as a receiver."""
        actions = []
        towards_goal = math.degrees(math.atan2(-world.ball_y,
                                               self.PITCH_HALF_LENGTH - world.ball_x))
        angles = [-40.0, -20.0, 0.0, 20.0, 40.0]
        if world.ball_x > 15.0 and min(abs(towards_goal - a) for a in angles) > 5.0:
            angles.append(towards_goal)
        for angle in angles:
            for distance in (9.0, 13.0, 17.0):
                x = world.ball_x + distance * math.cos(math.radians(angle))
                y = world.ball_y + distance * math.sin(math.radians(angle))
                if not self.valid_target(world, x, y):
                    continue
                first_speed = min(self.BALL_SPEED_MAX,
                                  distance * (1.0 - self.BALL_DECAY) + self.SELF_PASS_ARRIVAL)
                arrive_in = Tools.steps_required(first_speed, distance, self.BALL_DECAY,
                                                 self.BALL_SPEED_MAX)
                if arrive_in:
                    actions.append(CandidateAction("selfpass", x, y,
                                                   self.evaluation_function(world, x, y, True),
                                                   first_speed, arrive_in, self.SELF_PASS_RISK))
        return actions

    def dribble(self, world):
        actions = []
        towards_goal = math.degrees(math.atan2(-world.ball_y,
                                               self.PITCH_HALF_LENGTH - world.ball_x))
        nearest = min((math.hypot(o.x - world.ball_x, o.y - world.ball_y)
                       for o in world.opponents), default=99.0)
        for angle in (0, 25, -25, 50, -50, 80, -80, 120, -120, 180, towards_goal):
            dists = self.DRIBBLE_DISTS
            if abs(angle) <= 50 and nearest > 6.0:
                dists = dists + (11.0,)       # open field: carry the ball further
            for distance in dists:
                x = world.ball_x + distance * math.cos(math.radians(angle))
                y = world.ball_y + distance * math.sin(math.radians(angle))
                if abs(x) < self.PITCH_HALF_LENGTH - 1.0 and abs(y) < self.PITCH_HALF_WIDTH - 1.0:
                    actions.append(CandidateAction(
                        "dribble", x, y, self.evaluation_function(world, x, y, True)))
        return actions

    def valid_target(self, world, x, y):
        """A kick target must be on the pitch and 3-42 m away."""
        if abs(x) > self.PITCH_HALF_LENGTH - 1.0 or abs(y) > self.PITCH_HALF_WIDTH - 1.0:
            return False
        return 3.0 <= math.hypot(x - world.ball_x, y - world.ball_y) <= 42.0

    def add_kick_candidates(self, actions, world, kind, x, y, arrival_speeds, risk=0.0):
        if not self.valid_target(world, x, y):
            return
        distance = math.hypot(x - world.ball_x, y - world.ball_y)
        for arrival_speed in arrival_speeds:
            first_speed = min(self.BALL_SPEED_MAX,
                              distance * (1.0 - self.BALL_DECAY) + arrival_speed)
            arrive_in = Tools.steps_required(first_speed, distance, self.BALL_DECAY,
                                             self.BALL_SPEED_MAX)
            if arrive_in:
                actions.append(CandidateAction(kind, x, y,
                                               self.evaluation_function(world, x, y, True),
                                               first_speed, arrive_in, risk))

    # the MIN nodes
    def min_value(self, agent, world, action, alpha):
        """MIN node: the opponents' replies to one of our actions."""
        if action.kind == "hold":
            return self.value_of_hold(world)
        if action.kind == "dribble":
            return self.value_of_dribble(world, action, alpha)
        if action.kind == "shoot":
            return self.value_of_shot(agent, world, action)
        return self.value_of_kick(agent, world, action, alpha)

    def one_touch_speed(self, agent, dir_x, dir_y):
        return Tools.calc_max_velocity(
            AngleDeg(math.degrees(math.atan2(dir_y, dir_x))), agent.wm.self.kick_rate,
            agent.wm.ball.velocity, agent.server_params).r()

    def shot_probability(self, world, path):
        """Chance node of a shot: calibrated P(goal) from the time margins of
        their goalie and their best-placed field player against the ball path."""
        goalie_margin = field_margin = self.SHOT_MARGIN_CLIP
        points = [(c, x, y) for c, x, y in path if x <= self.PITCH_HALF_LENGTH]
        if not points:
            points = path[:1]
        for opponent in world.opponents:
            ox, oy = opponent.x + opponent.vel_x, opponent.y + opponent.vel_y
            control = self.GOALIE_CATCH_DIST if opponent.is_goalie else 1.0
            margin = INFINITY
            for cycle, x, y in points:
                need = max(0.0, math.hypot(x - ox, y - oy) - control) / self.PLAYER_SPEED_MAX
                if need - cycle < margin:
                    margin = need - cycle
            if opponent.is_goalie:
                goalie_margin = min(goalie_margin, margin)
            else:
                field_margin = min(field_margin, margin)
        clip = self.SHOT_MARGIN_CLIP
        return sigmoid(self.SHOT_W_GOALIE * clamp(goalie_margin, -clip, clip)
                       + self.SHOT_W_FIELD * clamp(field_margin, -clip, clip)
                       + self.SHOT_BIAS)

    def value_of_shot(self, agent, world, action):
        ball_x, ball_y = world.ball_x, world.ball_y
        distance = math.hypot(action.target_x - ball_x, action.target_y - ball_y)
        dir_x = (action.target_x - ball_x) / distance
        dir_y = (action.target_y - ball_y) / distance
        one_touch = self.one_touch_speed(agent, dir_x, dir_y)
        if one_touch >= 2.2:
            action.first_speed, action.extra_kick_cycles = one_touch, 0
        else:
            action.first_speed = 0.95 * self.BALL_SPEED_MAX
            action.extra_kick_cycles = 1 if one_touch >= 0.55 * action.first_speed else 2
        path, ending = self.simulate_ball_path(ball_x, ball_y, dir_x, dir_y,
                                               action.first_speed, action.extra_kick_cycles, 40)
        if ending != "goal":
            return -INFINITY
        p = self.shot_probability(world, path)
        value_if_saved = self.evaluation_function(world, self.PITCH_HALF_LENGTH - 3.0,
                                                  action.target_y, False)
        return p * self.GOAL_UTILITY + (1.0 - p) * value_if_saved

    def value_of_kick(self, agent, world, action, alpha):
        """Passes, through passes and clears.
           MIN: each opponent's reply is to intercept as early as he can. The
           reply is a chance node, p * win + (1 - p) * lose, with p from our
           time advantage. MIN keeps the lowest value; opponents nearest the
           target are tried first, and the search stops as soon as the value
           drops to alpha."""
        ball_x, ball_y = world.ball_x, world.ball_y
        distance = math.hypot(action.target_x - ball_x, action.target_y - ball_y)
        dir_x = (action.target_x - ball_x) / distance
        dir_y = (action.target_y - ball_y) / distance
        one_touch_speed = self.one_touch_speed(agent, dir_x, dir_y)
        if one_touch_speed >= action.first_speed:
            action.extra_kick_cycles = 0
        else:
            action.extra_kick_cycles = 1 if one_touch_speed >= 0.55 * action.first_speed else 2
        path, ending = self.simulate_ball_path(ball_x, ball_y, dir_x, dir_y,
                                               action.first_speed, action.extra_kick_cycles, 30)
        if ending == "own_goal":
            return -INFINITY
        our_cycle, our_x, our_y = INFINITY, None, None
        for mate in world.receivers:
            cycle, x, y = self.first_reach_on_path(mate, path, ending, True)
            if cycle < our_cycle:
                our_cycle, our_x, our_y = cycle, x, y
        if action.kind == "selfpass":      # the kicker runs onto his own pass
            cycle, x, y = self.first_reach_on_path(world.me, path, ending, True, 1)
            if cycle < our_cycle:
                our_cycle, our_x, our_y = cycle, x, y
        if our_x is None:                  # none of ours gets to it
            return self.evaluation_function(world, path[-1][1], path[-1][2], False)
        value_if_we_win = self.evaluation_function(world, our_x, our_y, True, our_cycle)

        value = value_if_we_win                # reply "nobody intercepts"
        if value <= alpha:
            return value
        noise_margin = self.KICK_NOISE * distance + action.risk_margin
        nearest_first = sorted(world.opponents,
                               key=lambda o: math.hypot(o.x - our_x, o.y - our_y))
        for opponent in nearest_first:
            cycle, x, y = self.first_reach_on_path(opponent, path, ending, False)
            if x is None:
                continue
            p = self.success_probability(cycle - our_cycle - noise_margin)
            value_if_lost = self.evaluation_function(world, x, y, False)
            value = min(value, p * value_if_we_win + (1.0 - p) * value_if_lost)
            if value <= alpha:
                return value                   # alpha cut-off
        return value

    def value_of_dribble(self, world, action, alpha):
        me, ball_x, ball_y = world.me, world.ball_x, world.ball_y
        dx, dy = action.target_x - ball_x, action.target_y - ball_y
        length = math.hypot(dx, dy)
        dir_x, dir_y = dx / length, dy / length
        turn = angle_between(math.degrees(math.atan2(dy, dx)), me.body_direction)
        turn_cycles = 0 if turn < 35.0 else (1 if turn < 100.0 else 2)
        total_cycles = turn_cycles + int(math.ceil(length / self.DRIBBLE_SPEED))
        path = []
        for cycle in range(1, total_cycles + 1):
            run = self.DRIBBLE_SPEED * max(0, cycle - turn_cycles)
            path.append((cycle, ball_x + dir_x * run, ball_y + dir_y * run))
        value_if_we_win = self.evaluation_function(world, action.target_x, action.target_y,
                                                   True, total_cycles)
        value = value_if_we_win
        if value <= alpha:
            return value
        for opponent in sorted(world.opponents,
                               key=lambda o: math.hypot(o.x - ball_x, o.y - ball_y)):
            margin, x, y = min((self.cycles_to_reach_point(opponent, px, py, 1.2) - cycle, px, py)
                               for cycle, px, py in path)
            p = self.success_probability(margin + self.DUEL_MARGIN)
            value = min(value, p * value_if_we_win
                        + (1.0 - p) * self.evaluation_function(world, x, y, False))
            if value <= alpha:
                return value
        return value

    def value_of_hold(self, world):
        ball_x, ball_y = world.ball_x, world.ball_y
        first_opponent = min((self.cycles_to_reach_point(o, ball_x, ball_y, 1.2)
                              for o in world.opponents), default=99.0)
        p = self.success_probability(first_opponent - 2.0)
        return (p * self.evaluation_function(world, ball_x, ball_y, True)
                + (1.0 - p) * self.evaluation_function(world, ball_x, ball_y, False)
                - self.HOLD_COST * (1.0 + 0.5 * self.consecutive_holds))

    def perform_action(self, agent, action):
        target = Vector2D(action.target_x, action.target_y)
        if action.kind == "shoot":
            if action.extra_kick_cycles == 0:
                Action.kick_one_step(agent, target)
            else:
                Action.kick(agent, target, 1)
        elif action.kind in ("pass", "through", "selfpass"):
            Action.kick(agent, target, action.arrive_in)
        elif action.kind == "dribble":
            Action.dribble(agent, target)
        elif action.kind == "clear":
            Action.clear(agent)
        Action.hold(agent)

    def off_ball(self, agent) -> None:
        try:
            world = self.read_world(agent)
            if self.try_tackle(agent, world) or self.chase_ball(agent, world):
                return
            wm = agent.wm
            table = wm.intercept_table
            fastest_mate_steps = min((m.ball_reach_steps for m in world.teammates), default=999)
            our_ball = (wm.kickable_teammate_existance or
                        min(table.self_reach_steps, fastest_mate_steps)
                        < table.first_opponent_reach_steps)
            if our_ball:
                self.support_attack(agent, world, fastest_mate_steps)
            else:
                self.defend(agent, world, table.first_opponent_reach_steps)
            return
        except Exception as error:
            note(agent, "error", e=str(error)[:100])
        Action.go_to_point(agent, Tools.home_position(agent))
        Action.turn_to_ball(agent)

    def dash_power(self, agent, urgency):
        stamina = agent.wm.self.stamina / self.STAMINA_MAX
        if urgency >= 3:
            return 100.0 if stamina > 0.3 else 60.0
        if stamina < 0.35:
            return 30.0
        if urgency == 2:
            return 100.0 if stamina > 0.5 else 70.0
        if urgency == 1:
            return 70.0 if stamina > 0.5 else 40.0
        return 50.0 if stamina > 0.65 else 25.0

    def move_to(self, agent, target, urgency, distance_threshold):
        Action.go_to_point(agent, target, self.dash_power(agent, urgency), distance_threshold)
        Action.turn_to_ball(agent)

    # ------------------------------------------------------------ tackling
    def try_tackle(self, agent, world):
        """Tackle as a decision node: compare letting the carrier keep the ball
        with prob * (best tackle outcome) + (1 - prob) * (missed, we are frozen)."""
        wm = agent.wm
        probability = wm.self.tackle_probability
        if probability <= 0.0 or wm.kickable_teammate_existance or not (
                wm.kickable_opponent_existance or
                wm.intercept_table.first_opponent_reach_steps <= 1):
            return False
        ball_x, ball_y = world.ball_x, world.ball_y
        near_our_goal = math.hypot(ball_x + self.PITCH_HALF_LENGTH, ball_y) < 30.0
        if probability < (self.TACKLE_PROB_NEAR_GOAL if near_our_goal else self.TACKLE_PROB):
            return False
        direction, tackle_value = self.best_tackle_direction(world)
        if direction is None:
            return False
        value_keep = self.evaluation_function(world, ball_x, ball_y, False)
        value_fail = value_keep - self.TACKLE_FAIL_COST
        expected = probability * tackle_value + (1.0 - probability) * value_fail
        if expected <= value_keep + (0.0 if near_our_goal else 0.05):
            return False
        note(agent, "tackle", p=round(probability, 2), value=round(expected, 2))
        Action.tackle(agent, direction, False)
        return True

    def best_tackle_direction(self, world):
        """MAX over tackle directions of the MIN over who reaches the loose ball.
        Returns (direction relative to body, value)."""
        me, ball_x, ball_y = world.me, world.ball_x, world.ball_y
        ball_angle = math.degrees(math.atan2(ball_y - me.y, ball_x - me.x))
        ball_factor = 1.0 - 0.5 * angle_between(ball_angle, me.body_direction) / 180.0
        best_dir, best_value = None, -INFINITY
        for relative in range(-160, 161, 20):
            power = 100.0 * (1.0 - abs(relative) / 180.0) * 0.027 * ball_factor
            if power < 0.4:
                continue
            angle = math.radians(me.body_direction + relative)
            vel_x = world.ball_vel_x + power * math.cos(angle)
            vel_y = world.ball_vel_y + power * math.sin(angle)
            speed = math.hypot(vel_x, vel_y)
            if speed < 0.2:
                continue
            if speed > self.BALL_SPEED_MAX:
                vel_x, vel_y = vel_x * self.BALL_SPEED_MAX / speed, vel_y * self.BALL_SPEED_MAX / speed
                speed = self.BALL_SPEED_MAX
            path, ending = self.simulate_ball_path(ball_x, ball_y, vel_x / speed, vel_y / speed,
                                                   speed, 0, 30)
            if ending == "own_goal":
                continue
            our_cycle, our_x, our_y = INFINITY, None, None
            for mate in world.teammates:
                cycle, x, y = self.first_reach_on_path(mate, path, ending, True)
                if cycle < our_cycle:
                    our_cycle, our_x, our_y = cycle, x, y
            cycle, x, y = self.first_reach_on_path(me, path, ending, True, self.TACKLE_FREEZE)
            if cycle < our_cycle:
                our_cycle, our_x, our_y = cycle, x, y
            their_cycle, their_x, their_y = INFINITY, None, None
            for opponent in world.opponents:
                cycle, x, y = self.first_reach_on_path(opponent, path, ending, False)
                if cycle < their_cycle:
                    their_cycle, their_x, their_y = cycle, x, y
            end_x, end_y = path[-1][1], path[-1][2]
            # if they win the loose ball we are still a man down for 10 cycles
            frozen = self.TACKLE_FAIL_COST
            if our_x is None and their_x is None:
                # ball goes out of play: a throw-in / corner for them, less bad than open play
                value = 0.6 * self.evaluation_function(world, end_x, end_y, False)
            elif their_x is None:
                value = self.evaluation_function(world, our_x, our_y, True, our_cycle)
            elif our_x is None:
                value = self.evaluation_function(world, their_x, their_y, False) - frozen
            else:
                p = self.success_probability(their_cycle - our_cycle - 1.0)
                value = (p * self.evaluation_function(world, our_x, our_y, True, our_cycle)
                         + (1.0 - p) * (self.evaluation_function(world, their_x, their_y, False)
                                        - frozen))
            if value > best_value:
                best_dir, best_value = relative, value
        return best_dir, best_value

    def chase_ball(self, agent, world):
        wm, me = agent.wm, world.me
        if wm.kickable_teammate_existance:
            return False
        my_steps = wm.intercept_table.self_reach_steps
        i_am_fastest = all((my_steps, me.uniform_number) < (m.ball_reach_steps, m.uniform_number)
                           for m in world.teammates)
        if (i_am_fastest and my_steps <= wm.intercept_table.first_opponent_reach_steps) \
                or my_steps <= 1:
            note(agent, "chase")
            Action.intercept(agent)
            return True
        return False

    # ------------------------------------------------------------ defence
    def defend(self, agent, world, opponent_steps):
        wm, me = agent.wm, world.me
        if wm.kickable_opponent_existance:
            ball_x, ball_y = world.ball_x, world.ball_y
        else:                                   # where they will receive it
            point = Tools.inertia_point(Vector2D(world.ball_x, world.ball_y),
                                        Vector2D(world.ball_vel_x, world.ball_vel_y),
                                        max(0, opponent_steps), self.BALL_DECAY)
            ball_x, ball_y = point.x(), point.y()
        our_goal_x = -self.PITCH_HALF_LENGTH
        to_goal = math.hypot(our_goal_x - ball_x, ball_y) or 1.0
        to_goal_x, to_goal_y = (our_goal_x - ball_x) / to_goal, -ball_y / to_goal
        players = [me] + world.teammates

        carrier = Tools.nearest_to(world.field_opponents or world.opponents,
                                   Vector2D(ball_x, ball_y))
        run_x, run_y = self.carrier_direction(carrier, to_goal_x, to_goal_y)
        blocks = {p.uniform_number: self.block_point(p, ball_x, ball_y, run_x, run_y)
                  for p in players}
        presser = min(players, key=lambda p: (blocks[p.uniform_number][0], p.uniform_number))
        if presser is me:
            return self.press_ball_carrier(agent, world, blocks[me.uniform_number],
                                           ball_x, ball_y, to_goal_x, to_goal_y,
                                           opponent_steps)

        threats = sorted((o for o in world.field_opponents
                          if o is not carrier and
                          (math.hypot(o.x - our_goal_x, o.y) <= 45.0 or o.x <= ball_x + 15.0)),
                         key=lambda o: math.hypot(o.x - our_goal_x, o.y))
        others = [p for p in players if p is not presser]
        press_cycle = blocks[presser.uniform_number][0]
        # if the presser cannot get goal-side soon, someone must drop in front of goal
        need_goal_cover = to_goal < self.GOAL_COVER_DIST or press_cycle > self.LATE_PRESS_CYCLES
        if len(others) > len(threats) + need_goal_cover and to_goal > 30.0 \
                and press_cycle <= self.LATE_PRESS_CYCLES:
            outlet = max(others, key=lambda p: (p.x, -p.uniform_number))
            if outlet is me:
                note(agent, "outlet")
                return self.move_to(agent, Tools.home_position(agent), 0, 1.5)
            others.remove(outlet)

        jobs = []                               # (name, x, y)
        if need_goal_cover:                     # stand on the ball-goal line
            depth = clamp(0.35 * to_goal, 4.0, 14.0)
            jobs.append(("goal-cover", our_goal_x - to_goal_x * depth, -to_goal_y * depth))
        for opponent in threats[:len(others) - len(jobs)]:
            jobs.append(("mark",) + self.mark_point(opponent, ball_x, ball_y))
        while len(jobs) < len(others):          # cover between ball and goal
            depth = min(7.0 * len(jobs), 0.8 * to_goal) if jobs else min(7.0, 0.5 * to_goal)
            jobs.append(("cover", ball_x + to_goal_x * depth, ball_y + to_goal_y * depth))

        job, target_x, target_y = self.assign_roles(others, jobs)[me.uniform_number]
        target_x = clamp(target_x, -self.PITCH_HALF_LENGTH + 1.0, self.PITCH_HALF_LENGTH - 1.0)
        target_y = clamp(target_y, -self.PITCH_HALF_WIDTH + 1.0, self.PITCH_HALF_WIDTH - 1.0)
        distance = math.hypot(target_x - me.x, target_y - me.y)
        if to_goal < 35.0 and (job != "mark" or target_x < -self.PITCH_HALF_LENGTH + 30.0):
            urgency = 3
        else:
            urgency = 2 if ball_x < 0.0 and distance > 5.0 else 1
        note(agent, job)
        self.move_to(agent, Vector2D(target_x, target_y), urgency, 0.7)

    def carrier_direction(self, carrier, to_goal_x, to_goal_y):
        """Where the ball carrier is heading. Phase-1 assumed 'straight at our
        goal', so wingers running down the touch line were never met. Blend his
        actual running direction with the direction of our goal."""
        if carrier is None or carrier.speed < 0.2:
            return to_goal_x, to_goal_y
        run_x, run_y = carrier.vel_x / carrier.speed, carrier.vel_y / carrier.speed
        if run_x * to_goal_x + run_y * to_goal_y < -0.3:    # running away from our goal
            return to_goal_x, to_goal_y
        dir_x, dir_y = 0.6 * run_x + 0.4 * to_goal_x, 0.6 * run_y + 0.4 * to_goal_y
        norm = math.hypot(dir_x, dir_y) or 1.0
        return dir_x / norm, dir_y / norm

    def block_point(self, player, ball_x, ball_y, run_x, run_y):
        """Minimax reasoning for the presser: the carrier's reply is to keep
        dribbling in his running direction at about 0.8 m per cycle. Find the
        earliest point of that path where this player can stand 1 m goal-side
        of the ball. Returns (cycle, x, y)."""
        low_x = -self.PITCH_HALF_LENGTH + 1.0
        high_y = self.PITCH_HALF_WIDTH - 1.0
        x, y = ball_x, ball_y
        for cycle in range(40):
            run = self.OPPONENT_DRIBBLE_SPEED * cycle
            cx = max(low_x, ball_x + run_x * run)
            cy = clamp(ball_y + run_y * run, -high_y, high_y)
            gx, gy = -self.PITCH_HALF_LENGTH - cx, -cy
            norm = math.hypot(gx, gy) or 1.0
            x, y = cx + gx / norm * 1.0, cy + gy / norm * 1.0
            if self.cycles_to_reach_point(player, x, y, 0.5) <= cycle:
                return cycle, x, y
        return 40 + self.cycles_to_reach_point(player, x, y, 0.5), x, y

    def press_ball_carrier(self, agent, world, block, ball_x, ball_y,
                           to_goal_x, to_goal_y, opponent_steps):
        wm, me = agent.wm, world.me
        if wm.intercept_table.self_reach_steps <= opponent_steps + 1 and \
                not wm.kickable_opponent_existance:
            note(agent, "press-intercept")    # we can still win the loose ball
            Action.intercept(agent)
            return
        cycle, x, y = block
        near_our_goal = math.hypot(ball_x + self.PITCH_HALF_LENGTH, ball_y) < 35.0
        to_ball = math.hypot(me.x - ball_x, me.y - ball_y)
        me_to_goal = math.hypot(me.x + self.PITCH_HALF_LENGTH, me.y)
        ball_to_goal = math.hypot(ball_x + self.PITCH_HALF_LENGTH, ball_y)
        if to_ball < 3.0 and me_to_goal < ball_to_goal + 0.5:
            # goal-side and close: go for the ball itself (steal it or get in tackle range)
            next_x = world.ball_x + world.ball_vel_x
            next_y = world.ball_y + world.ball_vel_y
            x, y = next_x + 0.3 * to_goal_x, next_y + 0.3 * to_goal_y
            note(agent, "press-ball")
            Action.go_to_point(agent, Vector2D(x, y), self.dash_power(agent, 3), 0.3)
            Action.turn_to_ball(agent)
            return
        note(agent, "press")
        self.move_to(agent, Vector2D(x, y), 3 if (near_our_goal or to_ball < 15.0) else 2, 0.4)

    def mark_point(self, opponent, ball_x, ball_y):
        """Where to mark an opponent: goal-side of where he will be in 3
        cycles, leaning a quarter towards the ball; tighter the closer he is
        to our goal (1.2 m up to 4.5 m)."""
        x, y = opponent.x + 3.0 * opponent.vel_x, opponent.y + 3.0 * opponent.vel_y
        to_goal = math.hypot(-self.PITCH_HALF_LENGTH - x, y) or 1.0
        to_ball = math.hypot(ball_x - x, ball_y - y) or 1.0
        dir_x = 0.75 * (-self.PITCH_HALF_LENGTH - x) / to_goal + 0.25 * (ball_x - x) / to_ball
        dir_y = 0.75 * -y / to_goal + 0.25 * (ball_y - y) / to_ball
        norm = math.hypot(dir_x, dir_y) or 1.0
        gap = clamp(to_goal / 12.0, 1.2, 4.5)
        return x + dir_x / norm * gap, y + dir_y / norm * gap

    def assign_roles(self, players, jobs):
        """Best assignment of players to jobs, by trying every permutation
        (at most 3! = 6 here) and keeping the smallest sum of squared travel
        times. Every player runs the same search, so they all agree."""

        cost = [[self.cycles_to_reach_point(p, job[1], job[2], 0.5) ** 2 for job in jobs]
                for p in players]
        best_order, best_cost = None, INFINITY
        for order in all_orderings(list(range(len(jobs)))):
            total = sum(cost[i][j] for i, j in enumerate(order))
            if total < best_cost:
                best_order, best_cost = order, total
        return {p.uniform_number: jobs[j] for p, j in zip(players, best_order)}

    # ------------------------------------------------------------ support
    def support_attack(self, agent, world, fastest_mate_steps):
        """We have (or will get) the ball. Player 2 stays back as the last
        man; the others search candidate positions and move to the one with
        the best value_of_support_position."""
        wm, me = agent.wm, world.me
        if wm.kickable_teammate_existance or fastest_mate_steps <= 0:
            holder_x, holder_y = world.ball_x, world.ball_y
        else:                                    # where our team will have it
            point = Tools.inertia_point(Vector2D(world.ball_x, world.ball_y),
                                        Vector2D(world.ball_vel_x, world.ball_vel_y),
                                        fastest_mate_steps, self.BALL_DECAY)
            holder_x, holder_y = point.x(), point.y()
        home = Tools.home_position(agent)
        home_x, home_y = home.x(), home.y()

        if me.uniform_number == 2:
            return self.safety_position(agent, world, holder_x, holder_y, home_x, home_y)

        candidates = [(home_x, home_y), (me.x, me.y)]
        candidates += [(p.x(), p.y()) for p in Tools.points_around(home, 5.0, 8)]
        candidates += [(x, y) for x in (home_x + 5.0, home_x + 10.0,
                                        holder_x + 8.0, holder_x + 15.0)
                       for y in (home_y - 7.0, home_y, home_y + 7.0)]
        if holder_x > -15.0:
            # runs onto the offside line, so the holder has a forward option
            line_x = world.offside_line_x - 1.0
            candidates += [(line_x, y) for y in (-20.0, -10.0, -4.0, 4.0, 10.0, 20.0)]
        if holder_x > 15.0:
            length = self.PITCH_HALF_LENGTH
            candidates += [(length - 12, -6), (length - 12, 0), (length - 12, 6),
                           (length - 8, -3), (length - 8, 3), (length - 17, -10),
                           (length - 17, 10), (holder_x - 8, 0.4 * holder_y)]
        previous = (self.previous_support_target
                    if world.cycle - self.previous_support_cycle <= 3 else None)
        if previous:
            candidates.append(previous)

        best_value, target = -INFINITY, None
        for x, y in candidates:
            x = clamp(x, -self.PITCH_HALF_LENGTH + 2.0, self.PITCH_HALF_LENGTH - 3.0)
            y = clamp(y, -self.PITCH_HALF_WIDTH + 2.0, self.PITCH_HALF_WIDTH - 2.0)
            if x > world.offside_line_x - 0.8 and x > 0.0:
                x = world.offside_line_x - 0.8    # stay onside
            value = self.value_of_support_position(world, holder_x, holder_y, x, y,
                                                   home_x, home_y)
            if previous and abs(x - previous[0]) + abs(y - previous[1]) < 1.0:
                value += 0.05                     # keep the plan, avoid dithering
            if value > best_value:
                best_value, target = value, (x, y)
        self.previous_support_target, self.previous_support_cycle = target, world.cycle
        distance = math.hypot(target[0] - me.x, target[1] - me.y)
        urgency = 2 if holder_x > 0.0 and distance > 5.0 else (1 if distance > 4.0 else 0)
        note(agent, "support")
        self.move_to(agent, Vector2D(*target), urgency, 1.5)

    def safety_position(self, agent, world, holder_x, holder_y, home_x, home_y):
        """Player 2, the centre back, stays behind the ball and goal-side of
        the most advanced opponent, ready for a counter attack."""
        me = world.me
        target_x = clamp(min(home_x, holder_x - self.SAFETY_GAP), -self.PITCH_HALF_LENGTH + 12.0, 0.0)
        target_y = clamp(0.25 * holder_y, -8.0, 8.0)
        deepest = min(world.field_opponents, key=lambda o: o.x, default=None)
        if deepest is not None and deepest.x < target_x + 4.0:
            target_x, target_y = deepest.x - 3.0, 0.6 * deepest.y
        target_x = max(-self.PITCH_HALF_LENGTH + 6.0, target_x)
        note(agent, "safety")
        self.move_to(agent, Vector2D(target_x, target_y), 2 if me.x > target_x + 5.0 else 1, 1.0)

    def value_of_support_position(self, world, holder_x, holder_y, x, y, home_x, home_y):
        me = world.me
        distance = math.hypot(x - holder_x, y - holder_y)
        if not 4.0 <= distance <= 40.0:
            return -1.0
        first_speed = min(self.BALL_SPEED_MAX, distance * (1.0 - self.BALL_DECAY) + 1.0)
        arrive_in = Tools.steps_required(first_speed, distance, self.BALL_DECAY,
                                         self.BALL_SPEED_MAX) or 30
        path, _ = self.simulate_ball_path(holder_x, holder_y, (x - holder_x) / distance,
                                          (y - holder_y) / distance, first_speed)
        first_opponent = min((self.first_reach_on_path(o, path[:arrive_in], "out", False)[0]
                              for o in world.opponents), default=INFINITY)
        p = self.success_probability(first_opponent - arrive_in)
        value = (p * self.evaluation_function(world, x, y, True, arrive_in)
                 + (1.0 - p) * self.evaluation_function(world, x, y, False))
        value -= 0.008 * math.hypot(x - home_x, y - home_y)
        value -= 0.01 * max(0.0, math.hypot(x - me.x, y - me.y) - 6.0)
        for mate in world.teammates:
            gap = math.hypot(mate.x - x, mate.y - y)
            if gap < 7.0:
                value -= 0.15 * (7.0 - gap) / 7.0
        return value


class Agent2(StarterAgent):
    def on_ball(self, agent) -> None:
        return None

    def off_ball(self, agent) -> None:
        return None

# STARTER CODE ENDS HERE #
