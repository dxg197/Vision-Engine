# Photo Measure distribution policy

## Requested policy

Photo Measure should be free for individuals and companies to use, while the
rights holder reserves resale and commercial product integration. The proposed
name is **Free Personal and Internal Business Use License**. Calling it only
"non-commercial" would leave the intended company-use permission unclear.

`LICENSE-DRAFT.txt` contains concrete proposed terms. The licensor legal name,
copyright notice, and commercial licensing contact require confirmation before
public adoption. The supplied development archive does not make that ownership
decision or publish a license on an unidentified party's behalf.

| Example | Proposed permission |
| --- | --- |
| Individual measures furniture at home | Free |
| Restaurant measures storage areas or checks supplies | Free |
| Manufacturer uses the app on its own inspection station | Free |
| Employee uses it with a private internal inventory system | Free |
| Contractor charges for professional work and delivers an inspection report | Free use of the app; Outputs may be delivered |
| Company shares a free copy with notices and the same restrictions | Allowed |
| Company sells a rebranded copy or bundles it into a paid application | Separate written license required |
| Device maker embeds the engine in a product it sells | Separate written license required |
| Provider sells hosted/API access or automated processing credits | Separate written license required |
| Provider labels the app free but requires a paid bundle to access it | Separate written license required |
| Actual rights holder integrates Photo Measure into Diamond | Owner retains this right; an authorized partner needs the corresponding grant |

Ordinary use of the tool in a profitable business is deliberately permitted.
Commercializing access to the tool or embedding its implementation in a paid
offering is restricted. Reports, measurements, and point clouds do not inherit
software resale restrictions merely because the app produced them. Existing
third-party licenses and any valid prior grants remain intact.

## Release implementation

1. Confirm who owns or can license each covered component and complete the three
   publication fields in the draft. Confirm the narrow patent clause with the
   rights holder; it is not a promise about third-party patents.
2. Have counsel review and adopt the final software terms, including app-store
   acceptance and any distribution-channel requirements. Replace the draft
   label only after adoption; use the same final terms in both source projects.
3. Bundle the final license and dependency notices in the app and expose them in
   its About screen. Label the app "Free for personal and internal business use"
   and describe the separate commercial integration permission.
4. Keep the owner/authorized Diamond integration permission in writing. A public
   recipient does not acquire that right just by receiving a free copy.
5. Preserve notices and terms from actual resolved dependencies in compiled
   releases. Do not apply this custom policy to third-party components directly.

No license can make copying technically impossible or grant ownership of an
underlying idea. This policy defines authorized uses of the protected software.
The app does not add an activation server, paid API, tracking, or DRM to implement
these draft terms.

## Primary references

- Creative Commons [software guidance](https://creativecommons.org/faq/#can-i-apply-a-creative-commons-license-to-software)
  recommends using software-specific licensing instead of CC licenses.
- The [Open Source Definition](https://opensource.org/osd) permits redistribution,
  including sale. The proposed resale restrictions mean this should be described
  as proprietary/source-available software, not OSI open source.
- [PolyForm Internal Use 1.0.0](https://polyformproject.org/licenses/internal-use/1.0.0)
  is a useful established comparison, but the proposed policy here expressly adds
  personal use, free sharing, and the output/professional-work distinction.
- The [U.S. Copyright Office's Circular 1](https://www.copyright.gov/circs/circ01.pdf)
  explains copyright rights and ownership. A licensing policy cannot replace the
  owner's authority or protect ideas and methods as copyright expression.
