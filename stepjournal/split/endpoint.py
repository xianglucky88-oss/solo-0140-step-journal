from math import fsum

from .commitments import canonical_number, commitment


class CollectionEndpoint:
    """Client-side view of one collection source.

    The endpoint holds the model weights it needs (the checkpoint is public
    within the deployment) and its own raw feature rows. Nothing in
    :meth:`build_submission` contains a raw feature value: only a local
    partial dot product and per-feature commitments leave the endpoint.
    """

    def __init__(self, endpoint_id, weights, *, verify_indices=()):
        self.endpoint_id = endpoint_id
        self.weights = tuple(float(w) for w in weights)
        self.verify_indices = frozenset(verify_indices)
        if not self.weights:
            raise ValueError('endpoint requires at least one model weight')
        if any(i < 0 or i >= len(self.weights) for i in self.verify_indices):
            raise ValueError('verify indices outside model dimension')

    def build_submission(self, batch_id, observation_id, features):
        """Build a wire payload for one observation from local features.

        ``features`` maps feature index to the measured value. Indices owned
        by this endpoint feed the partial sum and get ``owner`` commitments;
        indices in ``verify_indices`` only get cross-checked commitments.
        """
        if not isinstance(features, dict) or not features:
            raise ValueError('features must be a non-empty index -> value mapping')
        roles, digests, owned_products = {}, {}, []
        used = set()
        for raw_index, raw_value in features.items():
            if type(raw_index) is not int or not 0 <= raw_index < len(self.weights):
                raise ValueError(f'feature index {raw_index!r} outside model dimension')
            if raw_index in used:
                raise ValueError(f'duplicate feature index {raw_index}')
            used.add(raw_index)
            value = canonical_number(raw_value)
            roles[raw_index] = 'verify' if raw_index in self.verify_indices else 'owner'
            digests[raw_index] = commitment(batch_id, raw_index, value)
            if roles[raw_index] == 'owner':
                owned_products.append(self.weights[raw_index] * value)
        if not used:
            raise ValueError('submission needs at least one feature commitment')
        payload = {
            'partial_sum': fsum(owned_products),
            'roles': {str(index): role for index, role in sorted(roles.items())},
            'digests': {str(index): digest for index, digest in sorted(digests.items())},
        }
        return payload

    @staticmethod
    def assert_privacy(payload):
        """Fail if a payload accidentally carries a raw feature vector."""
        forbidden = ('features', 'values', 'x', 'raw')
        leaked = [key for key in payload if key.lower() in forbidden]
        if leaked:
            raise AssertionError(f'raw feature keys must never leave an endpoint: {leaked}')
        if not isinstance(payload.get('digests'), dict):
            raise AssertionError('payload must contain commitments')
        return True
