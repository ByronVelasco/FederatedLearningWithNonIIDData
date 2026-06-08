from src.paradigms.cfl import (
    CFLParadigm
)

from src.paradigms.hfl import (
    HFLParadigm
)

from src.paradigms.sdfl import (
    SDFLParadigm
)

from src.paradigms.dfl import (
    DFLParadigm
)


class ParadigmFactory:

    @staticmethod
    def build(
        paradigm,
        strategy,
        global_model,
        clients,
        X_test,
        y_test,
        communication_rounds,
        batch_size,
        local_epochs,
        learning_rate,
        class_weights,
        mu=None
    ):

        if paradigm == "cfl":

            return CFLParadigm(

                strategy=
                strategy,

                global_model=
                global_model,

                clients=
                clients,

                X_test=
                X_test,

                y_test=
                y_test,

                communication_rounds=
                communication_rounds,

                batch_size=
                batch_size,

                local_epochs=
                local_epochs,

                learning_rate=
                learning_rate,

                class_weights=
                class_weights,

                mu=
                mu
            )
            
        elif paradigm == "hfl":

            return HFLParadigm(

                strategy=
                strategy,

                global_model=
                global_model,

                clients=
                clients,

                X_test=
                X_test,

                y_test=
                y_test,

                communication_rounds=
                communication_rounds,

                batch_size=
                batch_size,

                local_epochs=
                local_epochs,

                learning_rate=
                learning_rate,

                class_weights=
                class_weights,

                mu=
                mu
            )
            
        elif paradigm == "sdfl":

            return SDFLParadigm(

                strategy=
                strategy,

                global_model=
                global_model,

                clients=
                clients,

                X_test=
                X_test,

                y_test=
                y_test,

                communication_rounds=
                communication_rounds,

                batch_size=
                batch_size,

                local_epochs=
                local_epochs,

                learning_rate=
                learning_rate,

                class_weights=
                class_weights,

                mu=
                mu
            )
            
        elif paradigm == "dfl":

            if strategy == "fednova":

                raise ValueError(
                    "FedNova is not supported "
                    "for DFL."
                )

            return DFLParadigm(

                strategy=
                strategy,

                global_model=
                global_model,

                clients=
                clients,

                X_test=
                X_test,

                y_test=
                y_test,

                communication_rounds=
                communication_rounds,

                batch_size=
                batch_size,

                local_epochs=
                local_epochs,

                learning_rate=
                learning_rate,

                class_weights=
                class_weights,

                mu=
                mu
            )

        raise ValueError(
            f"Unknown paradigm: "
            f"{paradigm}"
        )