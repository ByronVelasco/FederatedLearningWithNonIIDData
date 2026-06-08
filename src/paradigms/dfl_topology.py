import random


class DFLTopology:

    def __init__(
        self,
        clients,
        seed=42,
        extra_edges=3
    ):
        self.clients = clients
        self.seed = seed
        self.extra_edges = (
            extra_edges
        )
        self.neighbors = {}
        self._build_topology()

    def _build_topology(self):

        random.seed(
            self.seed
        )

        client_ids = [
            client.client_id
            for client in self.clients
        ]

        self.neighbors = {
            client_id: []
            for client_id
            in client_ids
        }

        # =====================================
        # Connected backbone
        # =====================================

        for i in range(
            len(client_ids) - 1
        ):
            a = client_ids[i]
            b = client_ids[i + 1]
            self.neighbors[a].append(
                b
            )
            self.neighbors[b].append(
                a
            )

        # =====================================
        # Extra random edges
        # =====================================

        added = 0

        while added < self.extra_edges:

            a = random.choice(
                client_ids
            )

            b = random.choice(
                client_ids
            )

            if a == b:
                continue

            if b in self.neighbors[a]:
                continue

            self.neighbors[a].append(
                b
            )

            self.neighbors[b].append(
                a
            )

            added += 1

    def get_neighbors(
        self,
        client_id
    ):

        return self.neighbors[
            client_id
        ]

    def summary(self):

        print("\n")
        print("=" * 60)
        print(
            "DFL TOPOLOGY"
        )
        print("=" * 60)

        for client_id in sorted(
            self.neighbors.keys()
        ):

            print(

                f"Client "
                f"{client_id}"

                f" -> "

                f"{sorted(self.neighbors[client_id])}"
            )