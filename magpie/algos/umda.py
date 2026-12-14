import copy
import random

import magpie.core
import magpie.utils


class UMDA4GI(magpie.core.BasicAlgorithm):
    """Univariate Marginal Distribution Algorithm over the edits of the valid patches.

    Each generation, the marginal probability of every edit (operation, target and
    ingredient) is estimated from the patches selected in the current population, and
    the next population is sampled from that distribution.
    """

    def __init__(self):
        super().__init__()
        self.name = 'UMDA4GI'
        self.config['pop_size'] = 20
        self.config['k_max'] = 2
        self.config['select'] = 'valid'
        self.config['batch_reset'] = True

    def reset(self):
        super().reset()
        self.stats['gen'] = 0

    def setup(self, config):
        super().setup(config)
        sec = config['search.eda']
        self.config['pop_size'] = int(sec['pop_size'])
        self.config['k_max'] = int(sec['k_max'])
        if self.config['k_max'] < 1:
            msg = '[search.eda] k_max should be at least 1'
            raise magpie.core.ScenarioError(msg)
        self.config['select'] = sec['select'].strip().lower()
        if self.config['select'] not in ['valid', 'improving']:
            msg = '[search.eda] select should be "valid" or "improving"'
            raise magpie.core.ScenarioError(msg)
        tmp = sec['batch_reset'].lower()
        if tmp in ['true', 't', '1']:
            self.config['batch_reset'] = True
        elif tmp in ['false', 'f', '0']:
            self.config['batch_reset'] = False
        else:
            msg = '[search.eda] batch_reset should be Boolean'
            raise magpie.core.ScenarioError(msg)

    def aux_log_counter(self):
        gen = self.stats['gen']
        step = self.stats['steps']%self.config['pop_size']+1
        return f'{gen}-{step}'

    def run(self):
        try:
            # warmup
            self.hook_warmup()

            # initial population first to avoid wasting warmup
            offsprings = []
            tries = magpie.settings.edit_retries
            expected = self.config['pop_size']
            while tries and len(offsprings) < expected:
                sol = self.random_patch()
                if sol in offsprings:
                    tries -= 1
                    continue
                offsprings.append(sol)
            got = len(offsprings)
            if got < expected:
                self.report['stop'] = f'unable to fill initial population ({got} unique edits generated < {expected})'
                return

            # actual warmup
            self.warmup()

            # early stop if something went wrong during warmup
            if self.report['stop']:
                return

            # start!
            self.hook_start()

            # initial pop
            pop = self.evaluate_population(offsprings, interruptible=False)
            distribution = self.update_distribution(pop, {})

            # main loop
            while not self.stopping_condition():
                self.stats['gen'] += 1
                self.hook_main_loop()
                offsprings = self.sample_population(distribution)
                pop = self.evaluate_population(offsprings)
                distribution = self.update_distribution(pop, distribution)

        except KeyboardInterrupt:
            self.report['stop'] = 'keyboard interrupt'

        finally:
            # the end
            self.hook_end()

    def evaluate_population(self, offsprings, interruptible=True):
        pop = {}
        local_best_fitness = None
        for sol in offsprings:
            if interruptible and self.stopping_condition():
                break
            variant = magpie.core.Variant(self.software, sol)
            with self.software.add_to_env(counter=self.aux_log_counter(), patch=sol):
                run = self.evaluate_variant(variant)
            accept = best = False
            if run.status == 'SUCCESS':
                if self.dominates(run.fitness, local_best_fitness):
                    local_best_fitness = run.fitness
                    accept = True
                    if self.dominates(run.fitness, self.report['best_fitness']):
                        self.report['best_fitness'] = run.fitness
                        self.report['best_patch'] = sol
                        best = True
            self.hook_evaluation(variant, run, accept, best)
            pop[sol] = run
            self.stats['steps'] += 1
        return pop

    def select(self, pop):
        """ returns the patches the distribution is learnt from """
        selected = [sol for sol in pop if pop[sol].status == 'SUCCESS']
        if self.config['select'] == 'improving':
            ref = self.report['reference_fitness']
            selected = [sol for sol in selected if self.dominates(pop[sol].fitness, ref)]
        return selected

    def estimate_distribution(self, selected):
        """ returns the marginal probability of each edit of the selected patches """
        counts = {}
        for sol in selected:
            for edit in sol.edits:
                counts[edit] = counts.get(edit, 0) + 1
        total = sum(counts.values())
        return {edit: count/total for edit, count in counts.items()}

    def update_distribution(self, pop, previous):
        # the previous distribution is kept when no patch is selected
        # (empty before the first one, which makes sampling random)
        distribution = self.estimate_distribution(self.select(pop)) or previous
        self.hook_distribution(distribution)
        return distribution

    def sample_population(self, distribution):
        # elitism: the best patch found so far is always kept
        offsprings = [copy.deepcopy(self.report['best_patch'])]
        while len(offsprings) < self.config['pop_size']:
            offsprings.append(self.sample_patch(distribution, offsprings))
        return offsprings

    def sample_patch(self, distribution, offsprings):
        # edits are drawn without replacement, one more only while the patch
        # duplicates one already in the new population, up to k_max edits
        sol = magpie.core.Patch()
        candidates = dict(distribution)
        while candidates:
            edit = random.choices(list(candidates), weights=list(candidates.values()))[0]
            del candidates[edit]
            sol.edits.append(copy.deepcopy(edit))
            if sol not in offsprings or len(sol.edits) >= self.config['k_max']:
                break
        # still a duplicate (or nothing to sample from): random patch instead
        if not sol.edits or sol in offsprings:
            tries = magpie.settings.edit_retries
            while tries:
                sol = self.random_patch()
                if sol not in offsprings:
                    break
                tries -= 1
        return sol

    def random_patch(self):
        return magpie.core.Patch([self.create_edit(self.software.noop_variant)])

    def hook_main_loop(self):
        if self.config['batch_reset']:
            for a in self.config['batch_bins']:
                random.shuffle(a)
            self.hook_reset_batch()

    def hook_distribution(self, distribution):
        tmp = sorted(distribution.items(), key=lambda item: -item[1])
        msg = ' | '.join(f'{edit}: {prob:.3f}' for edit, prob in tmp)
        self.software.logger.debug('[search.eda] distribution over %d edits: %s', len(tmp), msg)

magpie.utils.known_algos.append(UMDA4GI)
