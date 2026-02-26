import random

from termcolor import colored


class LabelsDescriptor:
    def __init__(self, hide_label_name=False, max_descriptions_per_label=None):
        self.hide_label_name = hide_label_name
        self.max_descriptions_per_label = max_descriptions_per_label

        self.original_descriptions = {
            "AV Block - First-degree": [
                # "a dog"
                "Mild delay in electrical conduction between atria and ventricles. On the ECG image, look for a consistently prolonged PR interval (>200 ms) in all beats. The P waves and QRS complexes maintain a 1:1 relationship, but the distance between them is increased.",
                "Every P wave is followed by a QRS complex, but the PR interval is consistently prolonged beyond 200 milliseconds. In the ECG tracing, measure the distance from the start of the P wave to the start of the QRS complex - it will be longer than normal but consistent across all beats.",
                "Characterized by a prolonged PR interval on the ECG, indicating slowed conduction through the AV node. Visually, you'll see a regular rhythm with P waves and QRS complexes in a 1:1 ratio, but with an abnormally long, consistent gap between each P wave and its corresponding QRS complex.",
                "PR interval consistently prolonged (>200 ms) with all P waves followed by QRS complexes. On the ECG strip, use calipers or count small boxes to measure the PR interval - it should exceed 5 small boxes (each representing 40 ms) in all beats.",
                "Regular rhythm with 1:1 relationship between P waves and QRS complexes, but increased time for impulse to travel from atria to ventricles. The ECG will show a normal-looking tracing except for the extended PR segment, which appears as a longer flat line between the P wave and QRS complex.",
                "Normal P wave morphology and QRS complex duration, with the only abnormality being the extended PR interval. When examining the ECG, focus on the PR segment - it will be longer than usual but consistent across all beats, while other ECG components remain normal.",
                "May be asymptomatic and discovered incidentally. On a 12-lead ECG, this pattern will be consistent across all leads. Pay attention to leads II, III, and aVF, where the P waves and PR intervals are typically most visible.",
                "Can be a sign of enhanced vagal tone in athletes or a precursor to more advanced AV blocks. In an athlete's ECG, you might see this prolonged PR interval along with other signs of athletic heart, such as sinus bradycardia or early repolarization.",
            ],
            "AV Block - Second-degree": [
                # "a cat"
                "Intermittent failure of electrical conduction between atria and ventricles. In the ECG image, look for occasional P waves that are not followed by QRS complexes. There are two types: Mobitz I shows progressive PR prolongation before a dropped beat, while Mobitz II shows sudden conduction failure without PR prolongation.",
                "In Mobitz I (Wenckebach), the ECG will show PR intervals progressively lengthening until a P wave fails to conduct, resulting in a dropped QRS complex. Count the PR intervals - they get longer with each beat until a QRS is missing. In Mobitz II, the PR intervals remain constant but occasional P waves suddenly fail to conduct, visible as P waves without subsequent QRS complexes.",
                "ECG may show a pattern of gradually increasing PR intervals (Mobitz I) or abrupt failure of conduction (Mobitz II). In Mobitz I, look for groups of beats where the PR interval gradually increases until a beat is dropped. In Mobitz II, look for consistent PR intervals with occasional P waves that don't result in QRS complexes.",
                "Mobitz Type I (Wenckebach): On the ECG, observe groups of beats where the PR interval progressively lengthens until a P wave fails to conduct, resulting in a missing QRS complex. This creates a cyclic pattern that repeats.",
                "Mobitz Type II: In the ECG tracing, look for consistent PR intervals in conducted beats, but with sudden, unexpected P waves that are not followed by QRS complexes. The rhythm appears more irregular than Mobitz I.",
                "2:1 AV Block: The ECG will show a regular pattern where every other P wave conducts to the ventricles. You'll see two P waves for every QRS complex, with a consistent pattern of conducted and non-conducted P waves.",
                "High-grade AV block: On the ECG, observe multiple consecutive P waves that fail to conduct, but with some P waves still followed by QRS complexes. This creates a very irregular ventricular rhythm with frequent pauses.",
                "Can progress to third-degree AV block. When analyzing the ECG, pay attention to the relationship between P waves and QRS complexes over time, looking for patterns of non-conduction or progressive conduction delay.",
            ],
            "AV Block - Third-degree (Complete)": [
                # "elephant"
                "Complete dissociation of atrial and ventricular activity. On the ECG image, look for P waves and QRS complexes occurring independently of each other. There will be no relationship between P waves and QRS complexes, with a slow, regular QRS rhythm.",
                "P waves and QRS complexes occur independently. In the ECG tracing, you'll see more P waves than QRS complexes. The P waves will have a faster, regular rhythm, while QRS complexes will have a slower, regular rhythm. QRS complexes can be narrow (if escape rhythm is junctional) or wide (if ventricular).",
                "On the ECG, observe complete dissociation between P waves and QRS complexes. P waves will occur at a regular, normal, or increased rate, while QRS complexes will appear at a slower, regular rate. There will be no consistent relationship between P waves and QRS complexes.",
                "ECG shows complete dissociation between atrial and ventricular activity. Look for regular P waves occurring independently from regular QRS complexes. The P wave rate will typically be faster than the QRS rate.",
                "In the ECG, identify regular P waves at normal or increased rate, with slower, regular QRS complexes driven by an escape rhythm. The P waves will 'march through' the QRS complexes without any consistent relationship.",
                "QRS morphology depends on the escape pacemaker site. On the ECG, look for narrow QRS complexes if the rhythm is junctional, or wide QRS complexes if it's ventricular. The QRS rate is typically very slow, often less than 40 bpm.",
                "Ventricular rate typically very slow (< 40 bpm). On the ECG, measure the R-R intervals - they will be prolonged but regular. This slow rate can cause symptoms like syncope or heart failure.",
                "Medical emergency requiring immediate intervention. The ECG will show the characteristic complete dissociation of P waves and QRS complexes, often with a very slow ventricular rate, indicating the need for urgent pacemaker implantation.",
            ],
            "Atrial Fibrillation": [
                # "singer"
                "Irregular, often rapid heart rhythm causing poor blood flow. On the ECG image, look for the absence of P waves, replaced by rapid, irregular fibrillatory waves, and irregularly irregular QRS complexes with varying R-R intervals.",
                "ECG shows irregular baseline without distinct P waves, and irregularly irregular QRS complexes. Examine the baseline between QRS complexes - it will appear chaotic and wavy rather than flat. QRS complexes occur at unpredictable intervals.",
                "In the ECG, observe the absence of P waves, replaced by rapid oscillations (fibrillatory waves) best seen in leads V1 and V2. The ventricular rhythm is irregularly irregular, meaning QRS complexes occur at completely unpredictable intervals.",
                "On the ECG, note the absence of distinct P waves. Instead, look for rapid, irregular fibrillatory waves, which appear as a wavy or 'saw-toothed' baseline, most prominent in leads V1 and V2.",
                "Examine the R-R intervals on the ECG - they will vary continuously, creating an 'irregularly irregular' rhythm. No two R-R intervals should be the same when measured.",
                "QRS complexes are usually narrow unless there's concurrent bundle branch block or aberrant conduction. On the ECG, measure QRS width - if consistently >120 ms, consider additional conduction abnormalities.",
                "Assess the ventricular rate on the ECG. In uncontrolled AF, QRS complexes often occur rapidly (>100 bpm) and irregularly. In rate-controlled AF, QRS complexes occur more slowly but still irregularly.",
                "Look for signs of tachycardia-induced cardiomyopathy in persistent AF with rapid rates, such as low QRS voltages or nonspecific ST-T wave changes across multiple leads.",
            ],
            "Early Repolarization": [
                # "bird"
                "Variant of normal ECG with elevated QRS-ST junction (J point). On the ECG image, look for J-point elevation ≥0.1 mV (1 small box) in two or more contiguous leads, often with a concave upward ST-segment elevation.",
                "In the ECG tracing, identify J-point elevation, concave upward ST-segment elevation, and sometimes prominent T waves, especially in precordial leads V2-V4. The elevated ST segment will have an upward concavity, resembling a 'smiley face'.",
                "On the ECG, focus on the QRS-ST junction (J point), particularly in precordial leads V2-V4. Look for elevation of this junction, often with a characteristic 'fish-hook' or notched appearance, followed by ST segment elevation with an upward concavity.",
                "Measure the elevation of the J point (junction between QRS complex and ST segment) on the ECG. It should be elevated by at least 0.1 mV (1 small box) in two or more adjacent leads, most commonly in the precordial or inferior leads.",
                "Examine the downslope of the R wave on the ECG for a slurred or notched appearance (J wave), particularly in the inferior (II, III, aVF) and/or lateral (I, aVL, V4-V6) leads.",
                "Observe the ST segment elevation on the ECG. It should have an upward concavity (like a 'smiley face'), followed by tall, symmetric T waves in the same leads. This pattern helps differentiate early repolarization from acute pericarditis or myocardial infarction.",
                "Check the QRS complex duration on the ECG - it should be normal (<120 ms). The early repolarization pattern is often more pronounced at slower heart rates, so it may be more visible if the ECG shows sinus bradycardia.",
                "Compare the ECG to previous tracings if available. Early repolarization is usually a persistent finding, whereas acute ST elevation due to ischemia or infarction typically evolves over time.",
            ],
            "Ectopic Atrial Rhythm": [
                # "dark"
                "Abnormal rhythm originating from an ectopic focus in the atria. On the ECG image, look for P waves with morphology different from sinus P waves, usually occurring at a slower rate than normal sinus rhythm.",
                "Examine the P waves on the ECG - they will have a different morphology compared to sinus P waves. The P wave axis may be abnormal, and the P wave shape may be more peaked or flattened. The rate is often between 60-100 beats per minute.",
                "On the ECG, identify P waves with abnormal axis and morphology, indicating origin from an atrial site outside the sinus node. Pay special attention to the P wave shape in leads II, III, and aVF - they may be inverted if the ectopic focus is in the lower atria.",
                "Look for P wave morphology on the ECG that differs from sinus P waves. P waves may be negative in inferior leads (II, III, aVF) if originating from a low atrial focus, or may have a different shape or axis in other leads.",
                "Assess the atrial rhythm on the ECG - it should be regular, usually between 60-100 bpm. This rate is typically slower than sinus tachycardia but faster than sinus bradycardia. Measure the P-P intervals to confirm regularity.",
                "Examine the PR interval on the ECG. It may be shortened if the ectopic focus is closer to the AV node than the sinus node. Compare the PR interval to what would be expected for a sinus rhythm at the same rate.",
                "Check the QRS complexes on the ECG - they are usually normal unless there's a concurrent conduction abnormality. The relationship between P waves and QRS complexes should be consistent, typically 1:1.",
                "Compare the ECG to a previous tracing if available. Ectopic atrial rhythm may be intermittent or persistent. Look for transitions between sinus rhythm and ectopic atrial rhythm if present.",
            ],
            "Electrode Reversal": [
                # "boy"
                "Incorrect placement of ECG electrodes leading to misinterpretation. On the ECG image, look for abnormal axis, inverted P waves in lead I, or positive QRS in aVR, depending on which electrodes are reversed. The overall ECG appearance may be highly unusual or inconsistent.",
                "Examine the ECG for signs of improper electrode placement. Common indicators include abnormal P wave axis, unusual QRS morphology in specific leads, or patterns that seem physiologically impossible. Pay special attention to limb leads and their relationships.",
                "On the ECG, look for patterns that don't make physiological sense. For example, inverted P waves in lead I, a positive QRS complex in lead aVR, or identical appearances of certain leads that should be different. These can indicate various types of electrode reversals.",
                "In limb lead reversal, observe abnormal P wave axis, QRS axis, or unexpected positive/negative deflections in specific leads. For example, in LA/RA reversal, look for inverted P waves in lead I and a positive P wave in aVR.",
                "For RA/LL reversal, examine leads I and II on the ECG - they will appear identical. Lead III will appear as a flat line. This pattern is physiologically impossible and clearly indicates electrode misplacement.",
                "In LA/LL reversal, look for an inverted QRS complex in lead I on the ECG. Lead aVR will be less negative than usual, and lead II will resemble a typical lead I.",
                "For precordial lead misplacement, examine the R wave progression across V1-V6. Look for abrupt changes in QRS morphology between adjacent leads or an abnormal R wave progression pattern that doesn't fit the usual transition from V1 to V6.",
                "Always consider electrode reversal when the ECG shows bizarre or physiologically impossible patterns. Compare with previous ECGs if available to confirm if the unusual appearance is new and potentially due to technical error.",
            ],
            "Premature Ventricular Contractions": [
                # "dancer"
                "Extra heartbeats originating in the ventricles. On the ECG image, look for wide, bizarre QRS complexes not preceded by P waves, often followed by a compensatory pause. These complexes will appear earlier than expected in the normal rhythm.",
                "Identify ectopic beats on the ECG with wide, abnormally shaped QRS complexes, usually >120 ms in duration. These beats are not preceded by P waves and are often followed by a full compensatory pause. The T wave following a PVC is usually large and opposite in direction to the QRS.",
                "On the ECG, look for QRS complexes that are wide, bizarre, and not preceded by P waves. These PVCs will occur earlier than expected in the cardiac cycle. Pay attention to their frequency and pattern - they may occur in isolation or in patterns like bigeminy or trigeminy.",
                "Examine the ECG for QRS complexes that are wide (usually >120 ms) with abnormal morphology, occurring earlier than expected in the cardiac cycle. Use calipers or count small boxes to confirm the increased QRS duration of these beats.",
                "Look for the absence of a preceding P wave associated with the PVC on the ECG. Often, a PVC is followed by a compensatory pause - a longer R-R interval that 'compensates' for the early beat.",
                "Note the QRS axis of the PVC on the ECG - it often differs from the patient's normal QRS axis. The T wave following the PVC is typically large and discordant (opposite in direction) to the QRS complex of the PVC.",
                "Identify any patterns of PVCs on the ECG: isolated (occasional single PVCs), bigeminy (every other beat), trigeminy (every third beat), or runs (≥3 in a row, which would be classified as ventricular tachycardia).",
                "Assess the morphology and coupling interval of PVCs. Multifocal PVCs (different morphologies) or very frequent PVCs (>20% of beats) on the ECG may indicate underlying cardiac disease and require further evaluation.",
            ],
            "Wolff-Parkinson-White": [
                # "scary"
                "Presence of an extra electrical pathway between atria and ventricles. On the ECG image, look for the classic triad: short PR interval (<120 ms), delta wave (slurred upstroke of QRS), and widened QRS complex.",
                "Examine the ECG closely for the hallmark features: a short PR interval (usually <120 ms), a delta wave (a slurred, slow rise in the initial part of the QRS), and a widened QRS complex. These features may be subtle and require careful measurement.",
                "On the ECG, focus on the initial portion of the QRS complex. Look for a gradual, slurred upstroke (delta wave) that merges with the rest of the QRS, creating a fusion complex. This represents early activation of part of the ventricle via the accessory pathway.",
                "Measure the PR interval on the ECG - it should be notably short (<120 ms) due to rapid conduction through the accessory pathway, bypassing the normal delay in the AV node.",
                "Identify the delta wave on the ECG, which appears as a slurred upstroke of the QRS complex. This represents initial ventricular activation via the accessory pathway and is best seen in leads with prominent R waves.",
                "Note the widened QRS complex on the ECG, typically >110 ms, due to the fusion of normal and accessory pathway conduction. The QRS morphology often resembles a bundle branch block pattern.",
                "Observe secondary ST segment and T wave changes on the ECG. These are usually opposite in direction to the major delta wave and QRS deflection, creating a 'pseudo-infarct' pattern in some leads.",
                "Look for signs of associated tachyarrhythmias on the ECG, such as sudden onset of a regular, narrow-complex tachycardia (suggesting AV reentrant tachycardia) or irregular wide-complex tachycardia (suggesting atrial fibrillation with conduction via the accessory pathway).",
            ],
            "Low QRS Voltages": [
                # "OMG"
                "Reduced amplitude of QRS complexes throughout the ECG. On the ECG image, look for QRS complexes with amplitude <5mm in limb leads or <10mm in precordial leads. This low voltage should be consistent across multiple leads.",
                "Examine all leads of the ECG for uniformly low voltage QRS complexes. In limb leads, QRS amplitude should not exceed 5mm (0.5 mV), and in precordial leads, it should not exceed 10mm (1 mV). Use the standardization marker to ensure correct calibration.",
                "On the ECG, assess QRS amplitude in relation to the standardization marker. Normal ECGs are calibrated so that 1 mV = 10 mm. In low voltage ECGs, most or all QRS complexes will be less than half this height in limb leads, or less than this height in precordial leads.",
                "Look for consistently small QRS complexes across all leads of the ECG. This differs from localized low voltage, which might occur only in certain leads (e.g., in anterior MI). Low voltages should be a generalized finding.",
                "Consider the clinical context when interpreting low voltages on the ECG. In obese patients or those with COPD, low voltages may be due to increased distance between the heart and electrodes. In other cases, it may indicate pericardial effusion or infiltrative myocardial disease.",
                "Assess for other ECG changes that might accompany low voltages in specific conditions. For example, in pericardial effusion, you might also see electrical alternans (beat-to-beat alteration in QRS amplitude or axis).",
                "In the context of myocardial disease, look for other ECG signs that might accompany low voltages, such as non-specific ST-T wave changes, conduction abnormalities, or arrhythmias.",
                "When analyzing ECGs with tachyarrhythmias, be aware that very low voltages in this context could suggest cardiac tamponade, especially if voltages have decreased compared to prior ECGs.",
            ],
            "Q Wave Abnormal": [
                # "yes sir"
                "Pathological Q waves indicating possible prior myocardial infarction. On the ECG image, look for Q waves >40 ms wide and/or >25% of R wave height in the same lead, present in two or more contiguous leads.",
                "Carefully examine the initial deflection of the QRS complex in all leads. Pathological Q waves are abnormally deep or wide, often indicative of prior myocardial infarction. Look for Q waves >40 ms in width or >25% of the height of the following R wave in the same lead.",
                "On the ECG, identify Q waves in two or more contiguous leads that are either >40 ms wide or have a depth >25% of the R wave height in the same lead. These suggest areas of non-viable myocardium, typically due to prior infarction.",
                "Measure Q wave duration and depth on the ECG. Pathological Q waves should be >40 ms (1 small box) in duration or >1/3 the height of the corresponding R wave. Look for these in at least two anatomically contiguous leads.",
                "Identify the leads showing abnormal Q waves on the ECG to localize the area of infarction: anterior (V1-V4), lateral (I, aVL, V5-V6), or inferior (II, III, aVF). The distribution of Q waves helps determine the territory of the prior infarct.",
                "Distinguish pathological Q waves from normal septal Q waves on the ECG. Normal septal Q waves are typically narrow (<40 ms) and most commonly seen in lateral leads (I, aVL, V5, V6). They should not meet criteria for pathological Q waves.",
                "In the setting of acute myocardial infarction, observe the ECG for the evolution of Q waves over time. Initially, there may be ST elevation without Q waves. As the infarct evolves, Q waves may develop and persist, indicating full-thickness myocardial damage.",
                "When interpreting Q waves, consider the clinical context and compare with prior ECGs if available. Persistent abnormal Q waves after acute MI are associated with larger infarct size and poorer left ventricular function.",
            ],
        }
        self.descriptions = self._truncate_descriptions()
        if self.max_descriptions_per_label is not None:
            self._print_truncation_summary()

    def _truncate_descriptions(self):
        if self.max_descriptions_per_label is None:
            return self.original_descriptions

        truncated = {}
        for label, descs in self.original_descriptions.items():
            truncated[label] = descs[: self.max_descriptions_per_label]
        return truncated

    def _print_truncation_summary(self):
        for label in sorted(self.original_descriptions.keys()):
            original_count = len(self.original_descriptions[label])
            new_count = len(self.descriptions[label])

            if original_count > new_count:
                print(
                    colored(
                        f"{label} truncated from {original_count} to {new_count}",
                        "light_blue",
                    )
                )
            else:
                print(colored(f"{label} stayed the same ({original_count})", "green"))

    def _build_description(
        self,
        label,
        description_index,
        negative_description=False,
    ):
        raw_description = self.descriptions[label][description_index]
        if self.hide_label_name:
            desc = raw_description
        else:
            prefix = (
                "This image does not include: "
                if negative_description
                else "This image includes: "
            )
            desc = f"{prefix}{label}. Randomly selected description of {label}: {raw_description}"
        return desc

    def get_label_description(
        self, label, description_index=0, negative_description=False
    ):
        if label in self.descriptions:
            if 0 <= description_index < len(self.descriptions[label]):
                return self._build_description(
                    label, description_index, negative_description
                )
            else:
                raise IndexError(
                    f"Description index {description_index} is out of range for label '{label}'."
                )
        else:
            raise ValueError(f"Label '{label}' not found in the label descriptions.")

    def get_all_labels_descriptions(self, description_indices):
        """
        Returns 1 description per label. The ith label will have the description_indices[i] description from its list.
        description_indices: list of the indices of the descriptions to return for each label.
        """
        descriptions = []
        i = 0
        for label in sorted(self.descriptions.keys()):
            descriptions.append(
                self._build_description(
                    label, description_indices[i], negative_description=False
                )
            )
            i += 1
        return descriptions

    def get_all_labels_sorted(self):
        return sorted(self.descriptions.keys())

    def get_random_label_description(self, label, negative_description=False):
        random_description_index = random.randint(0, len(self.descriptions[label]) - 1)
        return self._build_description(
            label, random_description_index, negative_description
        )

    # function to return dict of all disease name -> list of builded descriptions
    def get_all_labels_dict(self, max_descriptions_per_label=None):
        all_labels_dict = {}
        for label in sorted(self.descriptions.keys()):
            all_labels_dict[label] = []
            for i in range(len(self.descriptions[label])):
                all_labels_dict[label].append(
                    self._build_description(label, i, negative_description=False)
                )
        if max_descriptions_per_label is not None:  # truncate
            for label in all_labels_dict:
                all_labels_dict[label] = all_labels_dict[label][
                    :max_descriptions_per_label
                ]
        return all_labels_dict


def test_labels_descriptor():
    # Initialize the LabelsDescriptor
    ld = LabelsDescriptor()

    # Test get_all_labels
    all_labels = ld.get_all_labels_sorted()
    print(f"All labels({len(all_labels)}): {all_labels}")

    # Test get_label_description
    afib_description = ld.get_label_description("Atrial Fibrillation")
    assert afib_description.startswith(
        "This image includes: Atrial Fibrillation"
    ), "Unexpected description format"

    # Test get_label_description with negative description
    negative_afib_description = ld.get_label_description(
        "Atrial Fibrillation", negative_description=True
    )
    assert negative_afib_description.startswith(
        "This image does not include: Atrial Fibrillation"
    ), "Unexpected negative description format"

    # Test get_random_label_description
    random_label = all_labels[0]  # Choose the first label for consistency
    random_description = ld.get_random_label_description(random_label)
    assert random_description.startswith(
        f"This image includes: {random_label}"
    ), "Unexpected random description format"

    # Test get_label_description with specific index
    specific_description = ld.get_label_description(
        "AV Block - First-degree", description_index=1
    )
    assert (
        "Every P wave is followed by a QRS complex" in specific_description
    ), "Unexpected specific description content"

    print("All tests passed!")


if __name__ == "__main__":
    # Run the test
    # test_labels_descriptor()
    pass

    ld = LabelsDescriptor()
    print(ld.get_all_labels_dict())
