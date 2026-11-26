# Adaptive Training for Prosthetic Control

How should a machine-learning prosthetic arm be trained, and does the way it is trained change how well it works and how well its user understands it?

This repository holds the code for my second PhD study, published at **IUI 2024**: [Comparing Teaching Strategies of a Machine Learning-based Prosthetic Arm](https://amu.hal.science/ISIR_ACIDE/hal-04527854v1). A fuller write-up is on my [portfolio](https://vaynees.github.io/projects/prosthesis/).

## The question

Some modern prosthetic arms read the electrical activity of the forearm muscles (EMG) and use machine learning to turn it into movements. The user teaches the arm by performing each gesture while the system records the signal. Most training programmes ask for gestures in a random order, and little is known about whether the order, and who chooses it, makes a difference.

## The study

51 able-bodied volunteers wore an EMG armband and taught a model (Linear Discriminant Analysis, scikit-learn) to recognise 8 hand gestures. The model was retrained after every example, and a prosthetic hand showed the gesture it recognised. Each participant was in one of three groups, which differed only in how the next gesture was chosen:

| Group | Who chooses the next gesture |
|---|---|
| **Random** | The system, in a shuffled order (baseline) |
| **User** | The participant (*teacher-led* in the paper) |
| **Machine** | The system, picking the gesture the model separates least well from the others (*learner-led* in the paper) |

After training, participants did a test, a task where they performed gestures they expected the arm to recognise or get wrong, and a questionnaire. The last two measure how well they understood the model.

## Results

<p align="center">
  <img src="figures/trial_accuracy.png" alt="Model accuracy over training trials for the Random, User and Machine groups" width="45%">
</p>

All three groups ended at similar accuracy, but with different learning rates.

<p align="center">
  <img src="figures/delta_accuracy.png" alt="Gain in model accuracy for the Random, User and Machine groups" width="40%">
  &nbsp;&nbsp;
  <img src="figures/learning_rate.png" alt="Learning rate for the Random, User and Machine groups" width="40%">
</p>

*Left: gain in accuracy between the first and last model. Right: learning rate, the slope of the log error against the log number of examples. It is negative because errors fall, so a more negative value means errors fell faster. Bars show means with error bars; stars mark significant differences between groups.*

## Takeaways

- **Machine-selected gestures gave the largest accuracy gain and the fastest error reduction**, even though final accuracy was similar in all groups.
- **Machine-selected gestures led to a better understanding of the model.** Only these participants' ratings of the model's accuracy matched its true accuracy, and they were better at anticipating which gestures it would recognise.
- **Self-chosen practice was not better.** It gave the smallest gain and the weakest understanding of the model.
- **A sensible next step is sharing the initiative**, for example letting users lead early on and handing over to machine-selected gestures later. Whether users find these strategies engaging was not measured.
- **Limits:** able-bodied volunteers, a single lab session. The results need testing with prosthesis users over several days.

## Reference

*Published at IUI 2024. Co-authored with Baptiste Caramiaux, [Nathanaël Jarrassé](https://www.n-jarrasse.fr/) and [Téo Sanchez](https://teo-sanchez.github.io/).*