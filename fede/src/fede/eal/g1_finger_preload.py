"""Source-bounded G1/Dex3 closure using native tactile facts and encoders.

This controller proposes only position references. It cannot change source
forces, limits, materials, cargo state, or the native success predicate.
"""
import math


class GentleRimClosure:
    def __init__(self, open_positions, maximum_positions, object_id, *, rate_rad_s=.02, preload_n=5., peak_stop_n=50., max_reference_lag_rad=.05):
        if set(open_positions) != set(maximum_positions):
            raise ValueError('source joint sets differ')
        self.open, self.maximum = dict(open_positions), dict(maximum_positions)
        self.object_id = object_id
        self.rate, self.preload, self.peak_stop, self.max_lag = rate_rad_s, preload_n, peak_stop_n, max_reference_lag_rad
        self.refs, self.ready_since = None, None
        self.report = {}

    def step(self, measured, summary, dt, now, *, palms_stable=True):
        if not math.isfinite(dt) or not 0 < dt <= .10000001:
            raise ValueError('actual source command dt required')
        if self.refs is None:
            self.refs = dict(self.open)
        if summary.get('available') is not True:
            self.ready_since = None
            self.report = {'status': 'unavailable', 'source': 'recorded_native_contact_window'}
            return dict(self.refs), False
        if any(abs(self.refs[n]-measured[n]) > self.max_lag + 1e-8 for n in self.refs):
            self.ready_since = None
            self.report = {'status': 'encoder_reference_lag_stop', 'source': 'native_joint_encoders'}
            return dict(self.refs), False
        forces, peaks = {}, {}
        for side in ('left','right'):
            for digit in ('thumb','index','middle'):
                key = side+'_'+digit
                rows = [r for r in summary.get('pairs',[]) if r['object_id'] == self.object_id and r['robot_link'].startswith(side+'_hand_'+digit+'_')]
                forces[key] = sum(r['normal_mean_n'] for r in rows)
                peaks[key] = max((r['normal_peak_step_n'] for r in rows), default=0.)
        object_peak = max((r['normal_peak_step_n'] for r in summary.get('pairs', [])
                           if r['object_id'] == self.object_id), default=0.)
        overpressure = object_peak > self.peak_stop
        contact_ready = all(forces[s+'_thumb'] >= 2. and max(forces[s+'_index'],forces[s+'_middle']) >= 2.
                            for s in ('left','right'))
        for name in self.refs:
            side,digit = name.split('_')[0],name.split('_')[2]
            force = forces[side+'_'+digit]
            direction = 1. if self.maximum[name] >= self.open[name] else -1.
            reference = self.refs[name]
            if overpressure or force > self.preload*1.3:
                reference -= direction*self.rate*dt
            elif palms_stable and force < self.preload*.8:
                reference += direction*self.rate*dt
            lo,hi = sorted((self.open[name],self.maximum[name]))
            reference = max(lo,min(hi,reference))
            # Position references cannot accumulate an arbitrary PD error.
            reference = max(measured[name]-self.max_lag,min(measured[name]+self.max_lag,reference))
            self.refs[name] = max(lo,min(hi,reference))
        ready = bool(contact_ready and palms_stable and not overpressure)
        if ready and self.ready_since is None:self.ready_since=now
        if not ready:self.ready_since=None
        self.report={'status':'overpressure_stop' if overpressure else 'preloading','normal_mean_n':forces,
            'normal_peak_step_n':peaks,'actual_joint_positions':{n:measured[n] for n in self.refs},
            'references':dict(self.refs),'maximum_reference_rad_s':self.rate,'closed_ray_maximum':dict(self.maximum),
            'source':'actual_native_force_window_and_encoders; original_source_motor_law_unchanged'}
        return dict(self.refs), bool(ready and now-self.ready_since>=.5)
